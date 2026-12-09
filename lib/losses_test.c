/* lib/losses.c against its ufsm sources: each loss's value and gradient against a host port of the source kernels' arithmetic
   (nn_loss.cu, nn_elem.cu, nn_vwt.cu, vwt_mv.c), on the configured backend; every gradient against central finite differences on
   the reference interpreter. */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "../src/jit.h"

typedef nt (*lossfn)(const nt *p);
enum { MAXP = 2 };

static uint64_t rs = 1;
static double urand(void) { rs = rs * 6364136223846793005ull + 1442695040888963407ull; return (double)(rs >> 11) * 0x1p-53; }
static int irand(int n) { return (int)(urand() * n); }

static int ck(const char *what, double got, double want, double tol)
{
    const double e = fabs(got - want) / (1 + fabs(want));
    if (!(e <= tol)) { printf("  FAIL %s: %.9g, reference %.9g\n", what, got, want); return 1; }
    return 0;
}
static int ckv(const char *what, const float *got, const double *want, int64_t n, double tol)
{
    for (int64_t i = 0; i < n; i++)
        if (!(fabs(got[i] - want[i]) / (1 + fabs(want[i])) <= tol)) {
            printf("  FAIL %s[%lld]: %.9g, reference %.9g\n", what, (long long)i, got[i], want[i]);
            return 1;
        }
    return 0;
}
static nt mkp(int i, const int64_t *sh, const float *v)
{
    char nm[16];
    snprintf(nm, sizeof nm, "lp%d", i);
    nt p = nt_param(nm, (int)sh[0], sh + 1);
    nt_param_set(p, v);
    return p;
}
/* the loss and its gradients on the configured backend */
static double run(lossfn f, int np, const int64_t (*sh)[6], float *const *v, float *const *g)
{
    nt p[MAXP], gr[MAXP];
    for (int i = 0; i < np; i++) p[i] = mkp(i, sh[i], v[i]);
    nt_step_begin();
    nt L = f(p);
    nt_grad(L, np, p, gr);
    float l;
    nt_out(L, &l);
    for (int i = 0; i < np; i++) nt_out(gr[i], g[i]);
    nt_step_end();
    nt_free_all();
    return l;
}
/* nt_grad against central differences, in double on the reference interpreter */
static int fd(const char *name, lossfn f, int np, const int64_t (*sh)[6], float *const *v)
{
    const int bk = nwc_backend();
    nwc_set_backend(BK_REF);
    nt p[MAXP], g[MAXP];
    for (int i = 0; i < np; i++) p[i] = mkp(i, sh[i], v[i]);
    nt_step_begin();
    nt_grad(f(p), np, p, g);
    nwc_ref_run(np, g);
    int bad = 0;
    double worst = 0;
    for (int i = 0; i < np && !bad; i++)
        for (int64_t k = 0, n = nt_numel(p[i]); k < n; k++) {
            const double x = p[i]->val[k], h = 1e-6 * (1 + fabs(x));
            p[i]->val[k] = x + h;
            const double up = nt_item(f(p));
            p[i]->val[k] = x - h;
            const double dn = nt_item(f(p));
            p[i]->val[k] = x;
            const double d = (up - dn) / (2 * h), e = fabs(d - g[i]->val[k]) / (1 + fabs(d));
            worst = e > worst ? e : worst;
            if (!(e <= 1e-5)) {
                printf("  %s: d/dp%d[%lld] = %.10g, finite difference %.10g\n", name, i, (long long)k, g[i]->val[k], d);
                bad = 1;
                break;
            }
        }
    nt_step_end();
    nt_free_all();
    nwc_set_backend(bk);
    if (!bad) printf("  %-16s fd ok (worst relative error %.1e)\n", name, worst);
    return bad;
}
static double sp(double x) { return fmax(x, 0) + log1p(exp(-fabs(x))); }
static double sg(double x) { return 1 / (1 + exp(-x)); }
static double hub(double r, double d) { const double a = fabs(r); return a <= d ? 0.5 * r * r : d * (a - 0.5 * d); }
static double hubd(double r, double d) { return r > d ? d : r < -d ? -d : r; }
static int pdf(int a, int b) { int d = a - b; d -= 252 * (d > 126); d += 252 * (d <= -126); return d; }

/* ---- soft BCE + dice (nn_loss.cu loss_stats_k, loss_fin_k; nn_common.cuh loss_grad_v) ---- */
enum { BN = 2, BC = 3, BS = 20 };
static uint8_t b_t[BN * BC * BS], b_m[BN * BS];
static const double b_pw = 1.7, b_dw = 0.6;
static nt f_bce(const nt *p)
{
    nt t = nt_muls(nt_cast(nt_input(NT_U8, 4, (int64_t[]){BN, BC, 4, 5}, b_t), NT_F32), 1.0 / 255);
    return nt_soft_bce_dice(p[0], t, nt_input(NT_U8, 3, (int64_t[]){BN, 4, 5}, b_m), b_pw, b_dw);
}
static int t_bce(void)
{
    static float x[BN * BC * BS], g[BN * BC * BS];
    for (int i = 0; i < BN * BC * BS; i++) x[i] = (float)(4 * urand() - 2), b_t[i] = (uint8_t)irand(256);
    for (int i = 0; i < BN * BS; i++) b_m[i] = (uint8_t)(i < BS ? irand(3) : irand(4) == 0);
    double st[BN * BC][5] = {{0}}, L = 0;
    int act = 0;
    for (int nc = 0; nc < BN * BC; nc++)
        for (int v = 0; v < BS; v++) {
            const int i = nc * BS + v, mb = b_m[nc / BC * BS + v];
            if (!mb) continue;
            const double xx = x[i], p = b_t[i] / 255.0, s = sg(xx), bce = b_pw * p * (sp(xx) - xx) + (1 - p) * sp(xx);
            st[nc][0] += mb, st[nc][1] += mb * bce, st[nc][2] += s * p, st[nc][3] += s, st[nc][4] += p;
        }
    for (int nc = 0; nc < BN * BC; nc++)
        if (st[nc][0] >= 1) act++, L += st[nc][1] / st[nc][0] + b_dw * (1 - (2 * st[nc][2] + 1) / (st[nc][3] + st[nc][4] + 1));
    L /= act;
    double gr[BN * BC * BS];
    for (int nc = 0; nc < BN * BC; nc++)
        for (int v = 0; v < BS; v++) {
            const int i = nc * BS + v, mb = b_m[nc / BC * BS + v];
            gr[i] = 0;
            if (!mb) continue;
            const double p = b_t[i] / 255.0, s = sg(x[i]), den = st[nc][3] + st[nc][4] + 1;
            double gg = mb * ((1 - p) * s - b_pw * p * (1 - s)) / fmax(st[nc][0], 1);
            gg += b_dw * -(2 * p * den - (2 * st[nc][2] + 1)) / (den * den) * s * (1 - s);
            gr[i] = gg / act;
        }
    const int64_t sh[1][6] = {{4, BN, BC, 4, 5}};
    int bad = ck("bce loss", run(f_bce, 1, sh, (float *[]){x}, (float *[]){g}), L, 1e-5);
    bad |= ckv("bce grad", g, gr, BN * BC * BS, 1e-5);
    return bad | fd("soft_bce_dice", f_bce, 1, sh, (float *[]){x});
}

/* ---- phasor targets (nn_elem.cu phase_tg_k) ---- */
static int t_phasor(void)
{
    uint8_t ph[2 * 8];
    for (int i = 0; i < 16; i++) ph[i] = (uint8_t)(i < 8 ? (int[]){0, 63, 126, 189, 251, 252, 255, 17}[i] : irand(256));
    float t[2 * 2 * 8], m[16];
    nt_step_begin();
    nt M, T = nt_phasor_targets(nt_input(NT_U8, 2, (int64_t[]){2, 8}, ph), &M);
    nt_out(T, t);
    nt_out(M, m);
    nt_step_end();
    int bad = 0;
    for (int n = 0; n < 2; n++)
        for (int i = 0; i < 8; i++) {
            const int v = ph[n * 8 + i];
            /* sincospif is exact at multiples of a quarter turn */
            double c = cos(M_PI * v / 126), s = sin(M_PI * v / 126);
            if (v % 63 == 0) c = (double[]){1, 0, -1, 0}[v / 63 % 4], s = (double[]){0, 1, 0, -1}[v / 63 % 4];
            const int known = v < 252, tc = known ? (int)nearbyint(127.5 + 127.5 * c) : 0, ts = known ? (int)nearbyint(127.5 + 127.5 * s) : 0;
            bad |= ck("phasor cos", t[(n * 2) * 8 + i] * 255, tc, 1e-4) | ck("phasor sin", t[(n * 2 + 1) * 8 + i] * 255, ts, 1e-4);
            bad |= ck("phasor mask", m[n * 8 + i], known, 0);
        }
    return bad;
}

/* ---- n n^T / density targets (nn_elem.cu unwrap_tg_k, packed_wt) ---- */
enum { UD = 7, UH = 8, UW = 9 };
static int t_unwrap(void)
{
    static uint8_t ph[UD * UH * UW];
    for (int z = 0; z < UD; z++)
        for (int y = 0; y < UH; y++)
            for (int x = 0; x < UW; x++) {
                const double f = 0.09 * z + 0.13 * y - 0.05 * x + 0.004 * x * y;
                ph[(z * UH + y) * UW + x] = irand(40) ? (uint8_t)(252 * (f - floor(f))) : 255;
            }
    const int s = 1, code = 1;
    const float dscale = 9, um = 7.9f, pum = 40, pw = 3;
    static float t[7 * UD * UH * UW], m[UD * UH * UW];
    nt_step_begin();
    nt M, T = nt_unwrap_targets(nt_input(NT_U8, 4, (int64_t[]){1, UD, UH, UW}, ph), s, dscale, code, um, pum, pw, &M);
    nt_out(T, t);
    nt_out(M, m);
    nt_step_end();
    int bad = 0, off = 0, on = 0;
    const int n = UD * UH * UW;
    for (int i = 0; i < n && !bad; i++) {
        const int z = i / (UH * UW), y = i / UW % UH, x = i % UW;
        int rt[7] = {0}, rm = 0;
        int ok = ph[i] < 252 && z >= s && z < UD - s && y >= s && y < UH - s && x >= s && x < UW - s;
        int a[6] = {0};
        if (ok) {
            const int sz = s * UH * UW, sy = s * UW;
            const int b[6] = {ph[i + sz], ph[i - sz], ph[i + sy], ph[i - sy], ph[i + s], ph[i - s]};
            for (int k = 0; k < 6; k++) a[k] = b[k], ok &= b[k] < 252;
        }
        if (ok) {
            const float sc = 1.f / (2.f * s * 252.f), gz = pdf(a[0], a[1]) * sc, gy = pdf(a[2], a[3]) * sc, gx = pdf(a[4], a[5]) * sc;
            const float rho = sqrtf(gz * gz + gy * gy + gx * gx);
            if (rho >= 1e-3f) {
                const float nz = gz / rho, ny = gy / rho, nx = gx / rho, xd = dscale * rho;
                const float c7[7] = {nz * nz, ny * ny, nx * nx, 0.5f + nz * ny, 0.5f + nz * nx, 0.5f + ny * nx, code ? xd / (1.f + xd) : fminf(1.f, xd)};
                for (int c = 0; c < 7; c++) rt[c] = (int)rintf(255.f * fminf(1.f, fmaxf(0.f, c7[c])));
                const float spc = um / rho, f = fminf(1.f, fmaxf(0.f, (pum - spc) / (0.5f * pum)));
                rm = (int)fminf(255.f, rintf(1.f + (pw - 1.f) * f));
                on++;
            }
        }
        bad |= ck("unwrap mask", m[i], rm, 0);
        for (int c = 0; c < 7; c++) {
            const double e = fabs(t[c * n + i] * 255 - rt[c]);
            off += e > 1e-3;
            if (e > 1.001) printf("  FAIL unwrap target %d of voxel %d: %g, reference %d\n", c, i, t[c * n + i] * 255, rt[c]), bad = 1;   /* a byte apart only at a float rounding tie */
        }
    }
    if (off > 2) printf("  FAIL unwrap: %d targets a byte off\n", off), bad = 1;
    if (on < 50) printf("  FAIL unwrap: only %d supervised voxels\n", on), bad = 1;
    return bad;
}

/* ---- wind4 (nn_loss.cu w4_stats_k, w4_fin_k, w4_grad_k) ---- */
enum { WN = 60 };
static uint8_t w_t[WN], w_c[WN], w_m[WN];
static nt f_w4(const nt *p)
{
    return nt_wind4_loss(p[0], p[1], nt_input(NT_U8, 1, (int64_t[]){WN}, w_t), nt_input(NT_U8, 1, (int64_t[]){WN}, w_c),
                         nt_input(NT_U8, 1, (int64_t[]){WN}, w_m));
}
static int t_wind4(void)
{
    static float a[WN], b[WN], ga[WN], gb[WN];
    for (int i = 0; i < WN; i++) {
        a[i] = (float)(4 * urand() - 2), b[i] = (float)(4 * urand() - 2);
        w_t[i] = (uint8_t)(irand(12) ? irand(252) : 252 + irand(4));
        w_c[i] = (uint8_t)(irand(10) ? irand(3) : 255);
        w_m[i] = (uint8_t)irand(3);
    }
    double ds[256][5] = {{0}};
    for (int i = 0; i < WN; i++) {
        if (w_c[i] >= 255 || w_t[i] >= 252 || !w_m[i]) continue;
        const double th = 2 * M_PI * w_t[i] / 252, w = w_m[i];
        double *s = ds[w_c[i]];
        s[0] += w, s[1] += w * (sp(a[i]) + sp(b[i])), s[2] += w * 0.5 * (a[i] + b[i]);
        s[3] += w * 0.5 * (a[i] * cos(th) + b[i] * sin(th)), s[4] += w * 0.5 * (b[i] * cos(th) - a[i] * sin(th));
    }
    double N = 0, L = 0;
    int gauge[256] = {0};
    for (int c = 0; c < 255; c++) {
        const double *s = ds[c];
        if (s[0] <= 0) continue;
        const double R[4] = {s[3], s[4], -s[3], -s[4]};
        int g = 0;
        for (int k = 1; k < 4; k++) if (R[k] > R[g]) g = k;
        N += s[0], L += s[1] - s[2] - R[g], gauge[c] = g;
    }
    L /= 2 * N;
    double ra[WN], rb[WN];
    for (int i = 0; i < WN; i++) {
        ra[i] = rb[i] = 0;
        if (w_c[i] >= 255 || w_t[i] >= 252 || !w_m[i]) continue;
        const double th = 2 * M_PI * (w_t[i] / 252.0 + 0.25 * gauge[w_c[i]]), k = w_m[i] * 0.5 / N;
        ra[i] = k * (sg(a[i]) - (0.5 + 0.5 * cos(th))), rb[i] = k * (sg(b[i]) - (0.5 + 0.5 * sin(th)));
    }
    const int64_t sh[2][6] = {{1, WN}, {1, WN}};
    int bad = ck("wind4 loss", run(f_w4, 2, sh, (float *[]){a, b}, (float *[]){ga, gb}), L, 1e-5);
    bad |= ckv("wind4 grad a", ga, ra, WN, 1e-5) | ckv("wind4 grad b", gb, rb, WN, 1e-5);
    return bad | fd("wind4", f_w4, 2, sh, (float *[]){a, b});
}

/* ---- count loss (nn_loss.cu count_seg_k, count_sum_k, count_apply_k) and pair loss (pgrad_k) on a smooth phase volume ---- */
enum { CD = 8, CN = CD * CD * CD, CK = 8, CL = 7, CP = 4096 };
static uint8_t c_ph[CN], c_wm[CN];
static int32_t c_idx[CK * (CL - 1)], p_i[CP], p_j[CP];
static float c_tg[CK], c_v[CK], p_dw[CP], p_w[CP];
static int64_t p_n;
static const double c_ds = 6;
static nt f_count(const nt *p)
{
    return nt_count_loss(p[0], nt_input(NT_I32, 2, (int64_t[]){CK, CL - 1}, c_idx), nt_input(NT_F32, 1, (int64_t[]){CK}, c_tg),
                         nt_input(NT_F32, 1, (int64_t[]){CK}, c_v), c_ds);
}
static nt f_pair(const nt *p)
{
    nt i = nt_input(NT_I32, 1, (int64_t[]){p_n}, p_i), j = nt_input(NT_I32, 1, (int64_t[]){p_n}, p_j);
    return nt_phase_pair_loss(p[0], p[1], i, j, nt_input(NT_F32, 1, (int64_t[]){p_n}, p_dw), nt_input(NT_F32, 1, (int64_t[]){p_n}, p_w));
}
static int t_count_pair(void)
{
    for (int z = 0; z < CD; z++)
        for (int y = 0; y < CD; y++)
            for (int x = 0; x < CD; x++) {
                const double f = 0.14 * z + 0.04 * y + 0.02 * x;
                const int i = (z * CD + y) * CD + x;
                c_ph[i] = irand(50) ? (uint8_t)(252 * (f - floor(f))) : 255;
                c_wm[i] = (uint8_t)(irand(5) ? 1 + irand(2) : 0);
            }
    const int nv = nt_count_segments(c_ph, CD, CD, CD, 1, CK, CL, 5, c_idx, c_tg, c_v);
    static float x[CN], g[CN], lc[CN], ls[CN], gc[CN], gs[CN];
    for (int i = 0; i < CN; i++) x[i] = (float)(urand() * 2 - 2), lc[i] = (float)(4 * urand() - 2), ls[i] = (float)(4 * urand() - 2);
    double L = 0, rg[CN] = {0};
    for (int k = 0; k < CK; k++) {
        if (!c_v[k]) continue;
        double tp = 0;
        for (int j = 0; j < CL - 1; j++) tp += exp(fmin(x[c_idx[k * (CL - 1) + j]], 20)) / c_ds;
        const double r = log((tp + .05) / (c_tg[k] + .05)), coef = (r > 0 ? 1 : -1) / (tp + .05);
        L += fabs(r);
        for (int j = 0; j < CL - 1; j++) rg[c_idx[k * (CL - 1) + j]] += coef * exp(x[c_idx[k * (CL - 1) + j]]) / c_ds;
    }
    L /= nv;
    for (int i = 0; i < CN; i++) rg[i] /= nv;
    const int64_t sh[2][6] = {{1, CN}, {1, CN}};
    int bad = nv < 3 ? printf("  FAIL count: %d valid segments\n", nv), 1 : 0;
    bad |= ck("count loss", run(f_count, 1, sh, (float *[]){x}, (float *[]){g}), L, 1e-5) | ckv("count grad", g, rg, CN, 1e-5);
    bad |= fd("count", f_count, 1, sh, (float *[]){x});

    p_n = nt_phase_pairs(c_ph, c_wm, CD, CD, CD, 1, (const float[]){2, 3}, 2, 1, p_i, p_j, p_dw, p_w, CP);
    if (p_n < 20 || p_n > CP) return printf("  FAIL pairs: %lld\n", (long long)p_n), 1;
    double sw = 0, wl = 0, rc[CN] = {0}, rs_[CN] = {0};
    for (int64_t q = 0; q < p_n; q++) {
        const int li = p_i[q], lj = p_j[q];
        const double w = p_w[q], ur = cos(2 * M_PI * p_dw[q]), ui = sin(2 * M_PI * p_dw[q]);
        const double sa = sg(lc[li]), sb = sg(ls[li]), sc = sg(lc[lj]), sd = sg(ls[lj]);
        const double ar = 2 * sa - 1, ai = 2 * sb - 1, br = 2 * sc - 1, bi = 2 * sd - 1;
        const double kr = ar * ur - ai * ui, ki = -(ar * ui + ai * ur), R = br * kr - bi * ki;
        const double na = sqrt(ar * ar + ai * ai) + 1e-6, nb = sqrt(br * br + bi * bi) + 1e-6, den = na * nb + .05;
        wl += w * (1 - R / den), sw += w;
        const double mr = br * ur + bi * ui, mi = bi * ur - br * ui, c0 = -w / den, c1 = w * R / (den * den);
        rc[li] += (c0 * mr + c1 * ar * nb / na) * 2 * sa * (1 - sa), rs_[li] += (c0 * mi + c1 * ai * nb / na) * 2 * sb * (1 - sb);
        rc[lj] += (c0 * kr + c1 * br * na / nb) * 2 * sc * (1 - sc), rs_[lj] += (-c0 * ki + c1 * bi * na / nb) * 2 * sd * (1 - sd);
    }
    for (int i = 0; i < CN; i++) rc[i] /= sw, rs_[i] /= sw;
    bad |= ck("pair loss", run(f_pair, 2, sh, (float *[]){lc, ls}, (float *[]){gc, gs}), wl / sw, 1e-5);
    bad |= ckv("pair grad c", gc, rc, CN, 1e-5) | ckv("pair grad s", gs, rs_, CN, 1e-5);
    return bad | fd("phase_pair", f_pair, 2, sh, (float *[]){lc, ls});
}

/* ---- shift-invariant phase and density losses (nn_vwt.cu vt_losses), multiview Huber (vwt_mv.c) ---- */
enum { VA = 3, VB = 4, VL = 6, VN = VA * VB * VL, VC = 4 };
static float v_tg[VN], v_pw[VN];
static int32_t v_c[VN];
static const double v_dp = 0.25, v_dd = 0.05;
static nt v_in(const float *d) { return nt_input(NT_F32, 3, (int64_t[]){VA, VB, VL}, d); }
static nt f_shift(const nt *p) { return nt_phase_shift_loss(p[0], v_in(v_tg), nt_input(NT_I32, 3, (int64_t[]){VA, VB, VL}, v_c), v_in(v_pw), v_dp, VC); }
static nt f_dens(const nt *p) { return nt_phase_density_loss(p[0], v_in(v_tg), nt_input(NT_I32, 3, (int64_t[]){VA, VB, VL}, v_c), v_in(v_pw), v_dd); }
static nt f_mv(const nt *p) { return nt_shift_huber(p[0], v_dp); }
static int t_vwt(void)
{
    static float ph[VN], inc[VN], g[VN];
    for (int i = 0; i < VN; i++) {
        v_c[i] = irand(6) ? 1 + irand(VC - 1) : 0;
        v_tg[i] = v_c[i] ? (float)(i % VL * 0.3 + urand()) : NAN;   /* vwt.h: no label is NaN */
        v_pw[i] = (float)urand();
        ph[i] = (float)(i % VL * 0.3 + 1.2 * urand()), inc[i] = (float)(0.3 + 0.1 * urand());
    }
    /* vt_losses, phase */
    double cs[VC][3] = {{0}}, cpsi[VC] = {0}, psi[VN] = {0}, wt = 0, lp = 0;
    for (int i = 0; i < VN; i++) {
        const double w = v_c[i] ? v_pw[i] : 0;
        if (w > 0) cs[v_c[i]][0] += w, cs[v_c[i]][1] += w * ph[i], cs[v_c[i]][2] += w * v_tg[i];
    }
    for (int c = 1; c < VC; c++) wt += cs[c][0];
    for (int i = 0; i < VN; i++) {
        const double w = v_c[i] ? v_pw[i] : 0;
        if (!(w > 0)) continue;
        const int c = v_c[i];
        const double r = (ph[i] - cs[c][1] / cs[c][0]) - (v_tg[i] - cs[c][2] / cs[c][0]);
        lp += w * hub(r, v_dp), psi[i] = w * hubd(r, v_dp), cpsi[c] += psi[i];
    }
    double rg[VN];
    for (int i = 0; i < VN; i++) {
        const double w = v_c[i] ? v_pw[i] : 0;
        rg[i] = w > 0 ? (psi[i] - w / cs[v_c[i]][0] * cpsi[v_c[i]]) / wt : 0;
    }
    const int64_t sh[1][6] = {{3, VA, VB, VL}};
    int bad = ck("shift loss", run(f_shift, 1, sh, (float *[]){ph}, (float *[]){g}), lp / wt, 1e-5) | ckv("shift grad", g, rg, VN, 1e-5);
    bad |= fd("phase_shift", f_shift, 1, sh, (float *[]){ph});
    /* vt_losses, density */
    double ld = 0, sd = 0, gi[VN] = {0};
    for (int i = 0; i < VN; i++) {
        if (!(i % VL > 0 && v_c[i] && v_c[i] == v_c[i - 1])) continue;
        const double wd = fmin(v_pw[i], v_pw[i - 1]);
        if (!(wd > 0)) continue;
        const double r = inc[i] - (v_tg[i] - v_tg[i - 1]);
        ld += wd * hub(r, v_dd), sd += wd, gi[i] = wd * hubd(r, v_dd);
    }
    for (int i = 0; i < VN; i++) gi[i] /= sd;
    bad |= ck("density loss", run(f_dens, 1, sh, (float *[]){inc}, (float *[]){g}), ld / sd, 1e-5) | ckv("density grad", g, gi, VN, 1e-5);
    bad |= fd("phase_density", f_dens, 1, sh, (float *[]){inc});
    /* vt_multiview: the residual's Huber about its mean */
    double mr = 0, lm = 0, mg = 0, gm[VN];
    for (int i = 0; i < VN; i++) mr += ph[i] / VN;
    for (int i = 0; i < VN; i++) lm += hub(ph[i] - mr, v_dp) / VN, mg += hubd(ph[i] - mr, v_dp) / VN;
    for (int i = 0; i < VN; i++) gm[i] = (hubd(ph[i] - mr, v_dp) - mg) / VN;
    bad |= ck("multiview loss", run(f_mv, 1, sh, (float *[]){ph}, (float *[]){g}), lm, 1e-5) | ckv("multiview grad", g, gm, VN, 1e-5);
    return bad | fd("shift_huber", f_mv, 1, sh, (float *[]){ph});
}

static int test_losses(void)
{
    rs = 12345;
    int bad = 0;
    bad |= t_bce();
    bad |= t_phasor();
    bad |= t_unwrap();
    bad |= t_wind4();
    bad |= t_count_pair();
    bad |= t_vwt();
    return bad;
}
NWC_TEST_F(losses, NWC_T_QUICK);
