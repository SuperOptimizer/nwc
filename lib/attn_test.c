/* Attention variants against plain-C evaluations of the reference formulas (~/ufsm/src/nn_attn.cu, nn_attn_ray.cu,
   nn_attn_dfm.cu) and finite differences of their gradients, on the reference interpreter. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/jit.h"

static int ck(const char *what, int ok)
{
    if (!ok) printf("  FAIL %s\n", what);
    return !ok;
}
static uint64_t rs = 12345;
static float rnd(void)
{
    rs = rs * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((rs >> 40) / 16777216.0 * 2 - 1);
}
static float *rv(int n, float sc)
{
    float *p = malloc(sizeof(float) * n);
    for (int i = 0; i < n; i++) p[i] = rnd() * sc;
    return p;
}
static double maxdiff(const float *a, const float *b, int n)
{
    double m = 0;
    for (int i = 0; i < n; i++) m = fmax(m, fabs((double)a[i] - b[i]));
    return m;
}
static nt in(int r, const int64_t *s, const float *d) { return nt_input(NT_F32, r, s, d); }

/* ---- naive block ---- */
static void ln(const float *x, const float *g, const float *b, float *y, int S, int C)
{
    for (int t = 0; t < S; t++) {
        double m = 0, v = 0;
        for (int c = 0; c < C; c++) m += x[t * C + c];
        m /= C;
        for (int c = 0; c < C; c++) v += (x[t * C + c] - m) * (x[t * C + c] - m);
        v /= C;
        for (int c = 0; c < C; c++) y[t * C + c] = (float)((x[t * C + c] - m) / sqrt(v + 1e-5) * g[c] + b[c]);
    }
}
static void lin(const float *x, const float *w, const float *b, float *y, int S, int I, int O)
{
    for (int t = 0; t < S; t++)
        for (int o = 0; o < O; o++) {
            double a = b[o];
            for (int i = 0; i < I; i++) a += x[t * I + i] * w[i * O + o];
            y[t * O + o] = (float)a;
        }
}
static void naive_block(const float *x, float *y, int S, int C, int Hn, int F, const float *pos, double base, float *const *P)
{
    const int hd = C / Hn, per = hd / 3;
    float *xn = malloc(4 * S * C), *qkv = malloc(4 * S * 3 * C), *o = calloc(S * C, 4), *x1 = malloc(4 * S * C), *h = malloc(4 * S * 2 * F),
          *g = malloc(4 * S * F), *m = malloc(4 * S * C);
    ln(x, P[0], P[1], xn, S, C);
    lin(xn, P[2], P[3], qkv, S, C, 3 * C);
    for (int t = 0; t < S; t++)   /* QK-norm per head (qkv rows: q | k | v), gain P[4] / P[5] */
        for (int p = 0; p < 2; p++)
            for (int hh = 0; hh < Hn; hh++) {
                float *e = qkv + t * 3 * C + p * C + hh * hd;
                double s = 0;
                for (int d = 0; d < hd; d++) s += e[d] * e[d];
                const float r = 1.f / sqrtf((float)(s / hd) + 1e-6f);
                for (int d = 0; d < hd; d++) e[d] *= r * (p ? P[5] : P[4])[hh * hd + d];
                if (pos)
                    for (int a = 0; a < 3; a++)
                        for (int i = 0; i < per / 2; i++) {
                            const double ang = pos[3 * t + a] * pow(base, -(double)i / (per / 2));
                            float *v = e + a * per + 2 * i, u0 = v[0], u1 = v[1];
                            v[0] = (float)(u0 * cos(ang) - u1 * sin(ang)), v[1] = (float)(u0 * sin(ang) + u1 * cos(ang));
                        }
            }
    for (int hh = 0; hh < Hn; hh++)
        for (int i = 0; i < S; i++) {
            double sc[64], mx = -1e30, z = 0;
            for (int j = 0; j < S; j++) {
                double a = 0;
                for (int d = 0; d < hd; d++) a += qkv[i * 3 * C + hh * hd + d] * qkv[j * 3 * C + C + hh * hd + d];
                sc[j] = a / sqrt(hd), mx = fmax(mx, sc[j]);
            }
            for (int j = 0; j < S; j++) sc[j] = exp(sc[j] - mx), z += sc[j];
            for (int d = 0; d < hd; d++) {
                double a = 0;
                for (int j = 0; j < S; j++) a += sc[j] / z * qkv[j * 3 * C + 2 * C + hh * hd + d];
                o[i * C + hh * hd + d] = (float)a;
            }
        }
    lin(o, P[6], P[7], m, S, C, C);
    for (int i = 0; i < S * C; i++) x1[i] = x[i] + m[i];
    ln(x1, P[8], P[9], xn, S, C);
    lin(xn, P[10], P[11], h, S, C, 2 * F);
    for (int t = 0; t < S; t++)
        for (int f = 0; f < F; f++) {
            const float a = h[t * 2 * F + f];
            g[t * F + f] = a / (1 + expf(-a)) * h[t * 2 * F + F + f];
        }
    lin(g, P[12], P[13], m, S, F, C);
    for (int i = 0; i < S * C; i++) y[i] = x1[i] + m[i];
    free(xn), free(qkv), free(o), free(x1), free(h), free(g), free(m);
}

static int test_block(void)
{
    int bad = 0;
    enum { S = 5, C = 12, Hn = 2, F = 4 };
    const int64_t shp[14][2] = {{C, 0}, {C, 0}, {C, 3 * C}, {3 * C, 0}, {C, 0}, {C, 0}, {C, C}, {C, 0}, {C, 0}, {C, 0}, {C, 2 * F}, {2 * F, 0}, {F, C}, {C, 0}};
    float *P[14], *x = rv(S * C, 1), pos[3 * S], y[S * C], ref[S * C];
    nt w[14];
    nt_step_begin();
    for (int i = 0; i < 14; i++) {
        const int r = shp[i][1] ? 2 : 1, n = (int)(shp[i][1] ? shp[i][0] * shp[i][1] : shp[i][0]);
        P[i] = rv(n, 0.5f);
        if (i == 0 || i == 8 || i == 4 || i == 5) for (int k = 0; k < n; k++) P[i][k] += 1;
        w[i] = in(r, shp[i], P[i]);
    }
    nt_grid_pos(pos, 1, 2, 2, 1);
    for (int use = 0; use < 2; use++) {
        nt_attn_block_p p = {Hn, use ? pos : nullptr, 10000, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], w[9], w[10], w[11], w[12], w[13]};
        nt_read(nt_attn_block(in(3, (int64_t[]){1, S, C}, x), &p), y);
        naive_block(x, ref, S, C, Hn, F, use ? pos : nullptr, 10000, P);
        bad |= ck(use ? "attn block rope" : "attn block", maxdiff(y, ref, S * C) < 2e-5);
    }
    nt_free_all();
    return bad;
}

/* ---- windows ---- */
static int test_window(void)
{
    int bad = 0;
    enum { D = 2, H = 4, W = 4, hd = 3 };
    float *q = rv(D * H * W * hd, 1), *k = rv(D * H * W * hd, 1), *v = rv(D * H * W * hd, 1), y[D * H * W * hd], ref[D * H * W * hd];
    const int win[3] = {1, 2, 2};
    nt_step_begin();
    const int64_t sh[5] = {1, D, H, W, hd};
    nt_read(nt_window_attention(in(5, sh, q), in(5, sh, k), in(5, sh, v), win, nullptr), y);
    for (int i = 0; i < D * H * W; i++) {   /* token i attends the tokens of its own window */
        const int zi = i / (H * W), yi = i / W % H, xi = i % W;
        double sc[16], mx = -1e30, z = 0;
        int js[16], n = 0;
        for (int j = 0; j < D * H * W; j++) {
            const int zj = j / (H * W), yj = j / W % H, xj = j % W;
            if (zj / win[0] == zi / win[0] && yj / win[1] == yi / win[1] && xj / win[2] == xi / win[2]) js[n++] = j;
        }
        for (int a = 0; a < n; a++) {
            double s = 0;
            for (int d = 0; d < hd; d++) s += q[i * hd + d] * k[js[a] * hd + d];
            sc[a] = s / sqrt(hd), mx = fmax(mx, sc[a]);
        }
        for (int a = 0; a < n; a++) sc[a] = exp(sc[a] - mx), z += sc[a];
        for (int d = 0; d < hd; d++) {
            double o = 0;
            for (int a = 0; a < n; a++) o += sc[a] / z * v[js[a] * hd + d];
            ref[i * hd + d] = (float)o;
        }
    }
    bad |= ck("window attention", maxdiff(y, ref, D * H * W * hd) < 1e-5);
    nt_free_all();
    return bad;
}

/* ---- rays ---- */
static int test_rays(void)
{
    int bad = 0;
    enum { D = 2, H = 3, W = 4, C = 4, heads = 2, S = D * H * W };
    /* (1) rows plan along v on axis 0: ray j of plane k = grid row (k, j, :), so ray attention is attention over each row of W tokens */
    const int Q = 3, Nr = 4, ad[1] = {0};
    float ray[D * Q * 8];
    memset(ray, 0, sizeof ray);
    ray[0] = 0;
    for (int k = 0; k < D; k++)
        for (int j = 0; j < Q; j++) {
            float *r = ray + (k * Q + j) * 8;   /* one sample's plan holds Q = 3 rays; the planes need D * 3 slots: use n = 1, Q = 6 */
            (void)r;
        }
    const int Q6 = D * H;   /* ray q = k * H + j */
    float *rays = calloc(Q6 * 8, 4);
    for (int k = 0; k < D; k++)
        for (int j = 0; j < H; j++) {
            float *r = rays + (k * H + j) * 8;
            r[0] = (float)j, r[1] = 0, r[2] = 0, r[3] = 1, r[6] = W, r[7] = (float)k;
        }
    (void)Q, (void)Nr, (void)ray;
    nt_step_begin();
    nt_rays *R = nt_rays_make(1, D, H, W, ad, Q6, W, rays);
    float *q = rv(S * C, 1), *k = rv(S * C, 1), *v = rv(S * C, 1), y[S * C], ref[S * C];
    const int64_t sh[3] = {1, S, C};
    nt_read(nt_ray_attention(in(3, sh, q), in(3, sh, k), in(3, sh, v), heads, R, nullptr, nullptr, nullptr, 0), y);
    nt Q_ = in(3, sh, q), K_ = in(3, sh, k), V_ = in(3, sh, v);
    nt heads_q[3];
    nt src[3] = {Q_, K_, V_};
    for (int i = 0; i < 3; i++)   /* [rows, W, heads, hd] -> [rows, heads, W, hd] */
        heads_q[i] = nt_permute(nt_reshape(src[i], 4, (int64_t[]){D * H, W, heads, C / heads}), (int[]){0, 2, 1, 3});
    nt o = nt_permute(nt_attention(heads_q[0], heads_q[1], heads_q[2], nullptr), (int[]){0, 2, 1, 3});
    nt_read(nt_reshape(o, 3, (int64_t[]){1, S, C}), ref);
    bad |= ck("ray attention on grid rows", maxdiff(y, ref, S * C) < 1e-5);
    /* (2) a slanted ray: gathering a linear field reproduces the field at the sample position; scatter of ones gives ones */
    float *rr = calloc(8, 4);
    rr[0] = 0.3f, rr[1] = 0.4f, rr[2] = 0.5f, rr[3] = 0.8f, rr[6] = 3, rr[7] = 1;   /* plane k = 1 of axis 0: u = y (3), v = x (4) */
    nt_rays *R2 = nt_rays_make(1, D, H, W, ad, 1, 4, rr);
    float f[S * 1], g[4], one[4];
    for (int z = 0; z < D; z++) for (int yy = 0; yy < H; yy++) for (int x = 0; x < W; x++) f[(z * H + yy) * W + x] = 2 * yy + 3 * x + 7 * z;
    nt_read(nt_rays_gather(in(3, (int64_t[]){1, S, 1}, f), R2, 0), g);
    int ok = 1;
    for (int i = 0; i < 3; i++) ok &= fabsf(g[i] - (2 * (0.3f + 0.5f * i) + 3 * (0.4f + 0.8f * i) + 7)) < 1e-5f;
    ok &= g[3] == 0;
    bad |= ck("ray gather bilinear", ok);
    float ones[4] = {1, 1, 1, 0}, sc[S];
    nt_read(nt_rays_scatter(in(4, (int64_t[]){1, 1, 4, 1}, ones), R2), sc);
    ok = 1;
    for (int i = 0; i < S; i++) ok &= sc[i] == 0 || fabsf(sc[i] - 1) < 1e-5f;
    int covered = 0;
    for (int i = 0; i < S; i++) covered += sc[i] != 0;
    bad |= ck("ray scatter normalised", ok && covered >= 4);
    (void)one;
    nt_rays_free(R), nt_rays_free(R2);
    nt_free_all();
    return bad;
}

/* ---- deformable ---- */
enum { dB = 1, dHn = 2, dhd = 2, dK = 2, dL = 2, dD = 2, dH = 3, dW = 2, dT = dD * dH * dW };
static const int64_t lvd[2][3] = {{dD, dH, dW}, {2 * dD, 2 * dH, 2 * dW}};
static const double lvf[2] = {1, 2};
static const int64_t grid[3] = {dD, dH, dW};
static nt deform(const float *v0, const float *v1, const float *off, const float *lg)
{
    nt vs[2] = {in(4, (int64_t[]){dB, dD * dH * dW, dHn, dhd}, v0), in(4, (int64_t[]){dB, 8 * dD * dH * dW, dHn, dhd}, v1)};
    return nt_deform_attention(2, vs, lvd, lvf, grid, in(6, (int64_t[]){dB, dT, dHn, dL, dK, 3}, off), in(4, (int64_t[]){dB, dT, dHn, dL * dK}, lg));
}
static int test_deform(void)
{
    int bad = 0;
    const int n0 = dD * dH * dW * dHn * dhd, n1 = 8 * n0, no = dT * dHn * dL * dK * 3, nl = dT * dHn * dL * dK;
    float *v0 = rv(n0, 1), *v1 = rv(n1, 1), *off = rv(no, 2.0f), *lg = rv(nl, 1), y[dT * dHn * dhd], ref[dT * dHn * dhd];
    nt_step_begin();
    nt_read(deform(v0, v1, off, lg), y);
    for (int t = 0; t < dT; t++)   /* nn_attn_dfm.cu k_dfm_fwd: centre (g + .5) f - .5 + offset, trilinear, zero outside, softmax over L K */
        for (int h = 0; h < dHn; h++) {
            const int tz = t / (dH * dW), ty = t / dW % dH, tx = t % dW;
            double a[8], mx = -1e30, z = 0, acc[dhd] = {0};
            for (int j = 0; j < dL * dK; j++) a[j] = lg[(t * dHn + h) * dL * dK + j], mx = fmax(mx, a[j]);
            for (int j = 0; j < dL * dK; j++) a[j] = exp(a[j] - mx), z += a[j];
            for (int l = 0; l < dL; l++)
                for (int k = 0; k < dK; k++) {
                    const float *o = off + (((t * dHn + h) * dL + l) * dK + k) * 3;
                    const double pz = (tz + .5) * lvf[l] - .5 + o[0], py = (ty + .5) * lvf[l] - .5 + o[1], px = (tx + .5) * lvf[l] - .5 + o[2];
                    const int z0 = (int)floor(pz), y0 = (int)floor(py), x0 = (int)floor(px);
                    for (int q = 0; q < 8; q++) {
                        const int zz = z0 + (q >> 2), yy = y0 + (q >> 1 & 1), xx = x0 + (q & 1);
                        if (zz < 0 || zz >= lvd[l][0] || yy < 0 || yy >= lvd[l][1] || xx < 0 || xx >= lvd[l][2]) continue;
                        const double w = (q >> 2 ? pz - z0 : 1 - (pz - z0)) * (q >> 1 & 1 ? py - y0 : 1 - (py - y0)) * (q & 1 ? px - x0 : 1 - (px - x0));
                        const float *vv = (l ? v1 : v0) + (((zz * lvd[l][1] + yy) * lvd[l][2] + xx) * dHn + h) * dhd;
                        for (int d = 0; d < dhd; d++) acc[d] += a[l * dK + k] / z * w * vv[d];
                    }
                }
            for (int d = 0; d < dhd; d++) ref[(t * dHn + h) * dhd + d] = (float)acc[d];
        }
    bad |= ck("deformable attention", maxdiff(y, ref, dT * dHn * dhd) < 1e-5);
    nt_free_all();
    /* gradients against central differences of a scalar loss sum(c * out) */
    float *cw = rv(dT * dHn * dhd, 1), *par[4] = {v0, v1, off, lg};
    const int np[4] = {n0, n1, no, nl};
    float *gr[4];
    nt_step_begin();
    {
        nt p[4], g[4];
        p[0] = nt_param("v0", 4, (int64_t[]){dB, dD * dH * dW, dHn, dhd});
        p[1] = nt_param("v1", 4, (int64_t[]){dB, 8 * dD * dH * dW, dHn, dhd});
        p[2] = nt_param("off", 6, (int64_t[]){dB, dT, dHn, dL, dK, 3});
        p[3] = nt_param("lg", 4, (int64_t[]){dB, dT, dHn, dL * dK});
        for (int i = 0; i < 4; i++) nt_param_set(p[i], par[i]);
        nt vs[2] = {p[0], p[1]};
        nt out = nt_deform_attention(2, vs, lvd, lvf, grid, p[2], p[3]);
        nt loss = nt_sum_all(nt_mul(out, in(3, (int64_t[]){dB, dT, dHn * dhd}, cw)));
        nt_grad(loss, 4, p, g);
        for (int i = 0; i < 4; i++) gr[i] = malloc(4 * np[i]), nt_read(g[i], gr[i]);
    }
    nt_step_end();
    nt_free_all();
    for (int i = 0; i < 4; i++) {
        double worst = 0;
        for (int e = 0; e < np[i]; e += 3) {
            double lo, hi;
            const float save = par[i][e], h = 1e-3f;
            float y2[dT * dHn * dhd];
            nt_step_begin();
            par[i][e] = save + h;
            nt_read(deform(par[0], par[1], par[2], par[3]), y2);
            for (int k = 0; k < dT * dHn * dhd; k++) hi = k ? hi + cw[k] * y2[k] : cw[0] * y2[0];
            par[i][e] = save - h;
            nt_read(deform(par[0], par[1], par[2], par[3]), y2);
            for (int k = 0; k < dT * dHn * dhd; k++) lo = k ? lo + cw[k] * y2[k] : cw[0] * y2[0];
            par[i][e] = save;
            nt_free_all();
            worst = fmax(worst, fabs((hi - lo) / (2 * h) - gr[i][e]) / (1 + fabs(gr[i][e])));
        }
        char nm[32];
        snprintf(nm, sizeof nm, "deformable grad %d", i);
        bad |= ck(nm, worst < 2e-2);
    }
    return bad;
}

static int test_attn(void)
{
    const int bk = nwc_backend();
    nwc_set_backend(BK_REF);
    int bad = test_block() | test_window() | test_rays() | test_deform();
    nwc_set_backend(bk);
    return bad;
}
NWC_TEST_F(attn, NWC_T_QUICK);
