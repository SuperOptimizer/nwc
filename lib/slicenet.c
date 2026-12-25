/* include/nt_slice.h: the whole-slice net, its Poisson solve and its losses, as compositions of nt ops */
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/nwc.h"
#include "nt_slice.h"

static const double PI = 3.14159265358979323846;

void nt_slice_defaults(nt_slice_cfg *c)
{
    static const int w[2][7] = {{96, 160, 256, 384, 480, 480}, {32, 96, 160, 256, 384, 480, 480}}, nb[2][7] = {{2, 2, 2, 2, 2, 1}, {1, 2, 2, 2, 2, 2, 1}};
    memset(c, 0, sizeof *c);
    c->fold = getenv("SLICE_FOLD") && atoi(getenv("SLICE_FOLD")) == 2 ? 2 : 4;
    const int f = c->fold == 2;
    c->levels = 6 + f, c->att = 4, c->heads = 8, c->mlp = 960;
    memcpy(c->w, w[f], sizeof w[f]), memcpy(c->nb, nb[f], sizeof nb[f]);
    c->zw = getenv("SLICE_ZW") ? atoi(getenv("SLICE_ZW")) : 0;
    const char *e = getenv("SLICE_WIDTHS");
    if (e && *e) {
        int n = 0;
        for (char *q = (char *)e; *q && n < NT_SL_MAXL; n++) {
            c->w[n] = (int)strtol(q, &q, 10), c->nb[n] = n || !f ? 2 : 1;
            if (*q == ',') q++;
        }
        c->levels = n, c->mlp = 2 * c->w[n - 1];
    }
}
int nt_slice_step(const nt_slice_cfg *c) { return c->fold << (c->levels - 1); }

typedef struct { nt_slice_par par; void *ctx; } sp;
static nt P(const sp *p, int rank, const int64_t *sh, int init, double a, const char *fmt, ...)
{
    char n[96];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(n, sizeof n, fmt, ap);
    va_end(ap);
    return p->par(p->ctx, n, rank, sh, init, a);
}
static nt chan(nt v) { return nt_reshape(v, 4, (int64_t[]){1, nt_dim(v, 0), 1, 1}); }
static nt conv(const sp *p, nt x, int64_t co, int k, int s, int init, const char *nm)
{
    const int64_t ci = nt_dim(x, 1);
    nt w = P(p, 4, (int64_t[]){co, ci, k, k}, init, init == NT_SL_NORMAL ? 1 / sqrt(3.0 * (double)(ci * k * k)) : (double)(ci * k * k), "%s.w", nm), b = P(p, 1, (int64_t[]){co}, NT_SL_ZERO, 0, "%s.b", nm);
    return nt_add(nt_conv(x, w, (int[]){s, s}, (int[]){k / 2, k / 2}, nullptr, 1), chan(b));
}
static nt act(const sp *p, nt x, const char *nm)   /* GroupNorm (16 channels a group) + SiLU */
{
    const int64_t c = nt_dim(x, 1);
    nt g = P(p, 1, (int64_t[]){c}, NT_SL_ONE, 0, "%s.g", nm), b = P(p, 1, (int64_t[]){c}, NT_SL_ZERO, 0, "%s.be", nm);
    return nt_silu(nt_group_norm(x, c < 16 ? 1 : (int)(c / 16), g, b, 1e-5));
}
static nt conv3(const sp *p, nt x, int64_t co, int init, const char *nm)
{
    const int64_t ci = nt_dim(x, 1);
    nt w = P(p, 5, (int64_t[]){co, ci, 3, 3, 3}, init, (double)(ci * 27), "%s.w", nm), b = P(p, 1, (int64_t[]){co}, NT_SL_ZERO, 0, "%s.b", nm);
    return nt_add(nt_conv(x, w, (int[]){1, 1, 1}, (int[]){1, 1, 1}, nullptr, 1), nt_reshape(b, 5, (int64_t[]){1, co, 1, 1, 1}));
}
/* a stack v [1][C][H][W] as [1][zw C / 4][H / fo][W / fo]: cells of 4 x fo x fo voxels, a 3D conv and a residual block over them */
static nt zstem(const sp *p, nt v, int fo, int zw)
{
    const int64_t C = nt_dim(v, 1), H = nt_dim(v, 2), W = nt_dim(v, 3);
    nt h = nt_pixel_unshuffle(nt_reshape(v, 5, (int64_t[]){1, 1, C, H, W}), (int[]){4, fo, fo});
    h = conv3(p, h, zw, NT_SL_HE, "zin");
    h = nt_add(h, conv3(p, act(p, conv3(p, act(p, h, "z.n0"), zw, NT_SL_HE, "z.c0"), "z.n1"), zw, NT_SL_ZERO, "z.c1"));
    return nt_reshape(h, 4, (int64_t[]){1, zw * (C / 4), H / fo, W / fo});
}
static nt res(const sp *p, nt x, const char *pre, int l, int k)
{
    const int64_t c = nt_dim(x, 1);
    char a[4][48];
    for (int i = 0; i < 4; i++) snprintf(a[i], sizeof a[i], "%s.%d.%d.%c%d", pre, l, k, i % 2 ? 'c' : 'n', i / 2);
    nt h = conv(p, act(p, x, a[0]), c, 3, 1, NT_SL_HE, a[1]);
    return nt_add(x, conv(p, act(p, h, a[2]), c, 3, 1, NT_SL_ZERO, a[3]));
}
/* (the convs between levels have no activation before them: HE's gain of 2 in variance a conv would make the deep, smooth part
   thousands of times the picture's detail by the time it is back at the top, and the sheet lines are then never learnt)
   (the slope and line heads start random: from zero they send nothing back, the levels below follow the slope alone and the
   lines stay unlearnt for thousands of steps) */
static nt head(const sp *p, nt x, int64_t co, int init, const char *nm)
{
    char a[2][48];
    snprintf(a[0], sizeof a[0], "%s.n", nm), snprintf(a[1], sizeof a[1], "%s.c", nm);
    return conv(p, act(p, x, a[0]), co, 3, 1, init, a[1]);
}
static nt plane(nt x, int64_t c)   /* channel c of [1][C][H][W] as [H][W] */
{
    const int64_t H = nt_dim(x, 2), W = nt_dim(x, 3);
    return nt_reshape(nt_slice(x, (int64_t[]){0, c, 0, 0}, (int64_t[]){1, c + 1, H, W}), 2, (int64_t[]){H, W});
}
static nt at(nt v, int64_t i) { return nt_reshape(nt_slice(v, &i, (int64_t[]){i + 1}), 2, (int64_t[]){1, 1}); }
/* the unit vector from the centre and the distance on the grid of cells of st pixels */
static void frame(nt geo, int64_t h, int64_t w, int st, nt *ey, nt *ex, nt *r)
{
    nt y = nt_muls(nt_adds(nt_cast(nt_arange(h), NT_F32), 0.5), st), x = nt_muls(nt_adds(nt_cast(nt_arange(w), NT_F32), 0.5), st);
    nt dy = nt_expand(nt_sub(nt_reshape(y, 2, (int64_t[]){h, 1}), at(geo, 0)), 2, (int64_t[]){h, w});
    nt dx = nt_expand(nt_sub(nt_reshape(x, 2, (int64_t[]){1, w}), at(geo, 1)), 2, (int64_t[]){h, w});
    *r = nt_sqrt(nt_adds(nt_add(nt_square(dy), nt_square(dx)), 1e-6));
    *ey = nt_div(dy, *r), *ex = nt_div(dx, *r);
}

/* The orthonormal cosine transform's matrix C[k][i] = s_k cos(pi k (i + 1/2) / n) and the sine matrix S[k][i] = s_k sin(pi k (i + 1) / n):
   the forward difference of C's row k is -2 sin(pi k / 2n) S[k]. Kept for the process, one pair a size */
typedef struct { int64_t n; float *C, *S, *a; } dct;
static const dct *dct_of(int64_t n)
{
    static dct *T;
    static int nT;
    for (int i = 0; i < nT; i++)
        if (T[i].n == n) return &T[i];
    dct d = {n, malloc((size_t)(n * n) * sizeof(float)), malloc((size_t)(n * n) * sizeof(float)), malloc((size_t)n * sizeof(float))};
    double *q = malloc((size_t)(4 * n) * sizeof *q);   /* sin(pi m / 2n), m = 0 .. 4n - 1: exact arguments whatever k i */
    if (!d.C || !d.S || !d.a || !q) nwc_fail("nt_poisson2: out of memory");
    for (int64_t m = 0; m < 4 * n; m++) q[m] = sin(PI * (double)m / (double)(2 * n));
    for (int64_t k = 0; k < n; k++) {
        const double s = sqrt((k ? 2.0 : 1.0) / (double)n);
        d.a[k] = (float)(-2 * sin(PI * (double)k / (double)(2 * n)));
        for (int64_t i = 0; i < n; i++) {
            d.C[k * n + i] = (float)(s * q[(k * (2 * i + 1) + n) % (4 * n)]);
            d.S[k * n + i] = (float)(s * q[2 * k * (i + 1) % (4 * n)]);
        }
    }
    free(q);
    dct *N = realloc(T, (size_t)(nT + 1) * sizeof *T);
    if (!N) nwc_fail("nt_poisson2: out of memory");
    T = N, T[nT++] = d;
    return &T[nT - 1];
}
nt nt_poisson2(nt gy, nt gx)
{
    if (nt_rank(gy) != 2 || nt_rank(gx) != 2 || nt_dim(gy, 0) != nt_dim(gx, 0) || nt_dim(gy, 1) != nt_dim(gx, 1)) nwc_fail("nt_poisson2: gy, gx [H][W] of one shape");
    const int64_t H = nt_dim(gy, 0), W = nt_dim(gy, 1);
    const dct h = *dct_of(H), w = *dct_of(W);
    nt Ch = nt_input_ref(NT_F32, 2, (int64_t[]){H, H}, h.C), Sh = nt_input_ref(NT_F32, 2, (int64_t[]){H, H}, h.S);
    nt Cw = nt_input_ref(NT_F32, 2, (int64_t[]){W, W}, w.C), Sw = nt_input_ref(NT_F32, 2, (int64_t[]){W, W}, w.S);
    nt a = nt_input_ref(NT_F32, 2, (int64_t[]){H, 1}, h.a), b = nt_input_ref(NT_F32, 2, (int64_t[]){1, W}, w.a);
    /* the normal equations in the transform's coordinates: (a^2 + b^2) u = a (Sh gy Cw') + b (Ch gx Sw') */
    nt Y = nt_matmul_f32(nt_matmul_f32(Sh, gy), nt_transpose(Cw, 0, 1)), X = nt_matmul_f32(nt_matmul_f32(Ch, gx), nt_transpose(Sw, 0, 1));
    nt L = nt_add(nt_square(a), nt_square(b)), zero = nt_eq(L, nt_const(0));
    nt q = nt_where(zero, nt_const(0), nt_div(nt_add(nt_mul(Y, a), nt_mul(X, b)), nt_where(zero, nt_const(1), L)));
    return nt_matmul_f32(nt_matmul_f32(nt_transpose(Ch, 0, 1), q), Cw);
}

void nt_slice_forward(const nt_slice_cfg *c, nt x, nt geo, nt_slice_out *o, nt_slice_par par, void *ctx)
{
    const sp pp = {par, ctx}, *p = &pp;
    const int64_t C = nt_dim(x, 1), H = nt_dim(x, 2), W = nt_dim(x, 3);
    const int L = c->levels, fo = c->fold, q4 = fo == 2;   /* (q4: the level at 1/4) */
    if ((fo != 2 && fo != 4) || nt_rank(x) != 4 || nt_dim(x, 0) != 1 || H % nt_slice_step(c) || W % nt_slice_step(c) || L < 4 || L > NT_SL_MAXL)
        nwc_fail("nt_slice_forward: x [1][C][H][W], fold 2 or 4, H and W multiples of nt_slice_step, 4 to %d levels", NT_SL_MAXL);
    /* each channel to mean 0, deviation 1 over the papyrus and its gaps (byte > 5); the outside stays far below */
    nt v = nt_cast(x, NT_F32), k = nt_cast(nt_gt(v, nt_const(5)), NT_F32);
    nt n = nt_max(nt_sum(k, 12, 1), nt_const(1)), m = nt_div(nt_sum(nt_mul(v, k), 12, 1), n);
    nt sd = nt_sqrt(nt_adds(nt_div(nt_sum(nt_mul(nt_square(nt_sub(v, m)), k), 12, 1), n), 1));
    v = nt_clamp(nt_div(nt_sub(v, m), sd), -4, 4);
    const int64_t h2 = H / fo, w2 = W / fo;
    nt ey, ex, r, f[4];
    frame(geo, h2, w2, fo, &ey, &ex, &r);
    f[0] = nt_muls(r, 1.0 / 1500), f[1] = ex, f[2] = ey, f[3] = nt_expand(at(geo, 2), 2, (int64_t[]){h2, w2});
    for (int i = 0; i < 4; i++) f[i] = nt_reshape(f[i], 4, (int64_t[]){1, 1, h2, w2});
    if (c->zw && (c->zw % 16 || C % 4)) nwc_fail("nt_slice_forward: zw a multiple of 16, slices of 4");
    v = nt_concat(5, (nt[]){c->zw && C > 4 ? zstem(p, v, fo, c->zw) : nt_pixel_unshuffle(v, (int[]){fo, fo}), f[0], f[1], f[2], f[3]}, 1);
    nt h = conv(p, v, c->w[0], 3, 1, NT_SL_HE, "in"), sk[NT_SL_MAXL];
    char nm[32];
    for (int l = 0; l < L; l++) {
        if (l) snprintf(nm, sizeof nm, "down.%d", l), h = conv(p, h, c->w[l], 3, 2, NT_SL_NORMAL, nm);
        for (int b = 0; b < c->nb[l]; b++) h = res(p, h, "enc", l, b);
        sk[l] = h;
    }
    if (c->att) {
        const int64_t D = c->w[L - 1], hh = nt_dim(h, 2), ww = nt_dim(h, 3), S = hh * ww;
        const int hd = (int)D / c->heads;
        if (D % c->heads || hd % 6) nwc_fail("nt_slice_forward: the last width / heads is not a multiple of 6");
        static float *pos;   /* (kept while the shape stays) */
        static int64_t ph, pw;
        if (ph != hh || pw != ww) free(pos), pos = malloc((size_t)S * 3 * sizeof *pos), nt_grid_pos(pos, 0, 1, (int)hh, (int)ww), ph = hh, pw = ww;
        nt t = nt_transpose(nt_reshape(h, 3, (int64_t[]){1, D, S}), 1, 2);
        for (int b = 0; b < c->att; b++) {
            const double sD = 1 / sqrt((double)D);
            const int64_t d1[1] = {D};
            nt_attn_block_p q = {.heads = c->heads, .pos = pos, .base = 10000};
            q.ln1g = P(p, 1, d1, NT_SL_ONE, 0, "att.%d.ln1g", b), q.ln1b = P(p, 1, d1, NT_SL_ZERO, 0, "att.%d.ln1b", b);
            q.wqkv = P(p, 2, (int64_t[]){D, 3 * D}, NT_SL_NORMAL, sD, "att.%d.wqkv", b), q.bqkv = P(p, 1, (int64_t[]){3 * D}, NT_SL_ZERO, 0, "att.%d.bqkv", b);
            q.qg = P(p, 1, d1, NT_SL_ONE, 0, "att.%d.qg", b), q.kg = P(p, 1, d1, NT_SL_ONE, 0, "att.%d.kg", b);
            q.wo = P(p, 2, (int64_t[]){D, D}, NT_SL_ZERO, 0, "att.%d.wo", b), q.bo = P(p, 1, d1, NT_SL_ZERO, 0, "att.%d.bo", b);
            q.ln2g = P(p, 1, d1, NT_SL_ONE, 0, "att.%d.ln2g", b), q.ln2b = P(p, 1, d1, NT_SL_ZERO, 0, "att.%d.ln2b", b);
            q.w1 = P(p, 2, (int64_t[]){D, 2 * c->mlp}, NT_SL_NORMAL, sD, "att.%d.w1", b), q.b1 = P(p, 1, (int64_t[]){2 * c->mlp}, NT_SL_ZERO, 0, "att.%d.b1", b);
            q.w2 = P(p, 2, (int64_t[]){c->mlp, D}, NT_SL_ZERO, 0, "att.%d.w2", b), q.b2 = P(p, 1, d1, NT_SL_ZERO, 0, "att.%d.b2", b);
            t = nt_attn_block(t, &q);
        }
        h = nt_reshape(nt_transpose(t, 1, 2), 4, (int64_t[]){1, D, hh, ww});
    }
    const int64_t h4 = H / 4, w4 = W / 4;
    for (int l = L - 2; l >= 0; l--) {
        snprintf(nm, sizeof nm, "up.%d", l);
        h = nt_add(nt_upsample_nearest(conv(p, h, c->w[l], 1, 1, NT_SL_NORMAL, nm), (int[]){2, 2}), sk[l]);
        for (int b = 0; b < c->nb[l]; b++) h = res(p, h, "dec", l, b);
        if (l == q4 + 1) {
            nt e = nt_upsample_linear(head(p, nt_detach(h), 1, NT_SL_ZERO, "err"), (int64_t[]){h4, w4}, 0);
            e = nt_clamp(plane(e, 0), -20, 20);
            o->err = nt_adds(nt_add(nt_relu(e), nt_log(nt_adds(nt_exp(nt_neg(nt_abs(e))), 1))), 0.02);
        }
        if (l == q4) {   /* size (spacings differ tenfold) and direction, from the frame (outward, round) to (down, right) */
            nt g = head(p, h, 2, NT_SL_NORMAL, "slope");
            nt mg = nt_muls(nt_exp(nt_clamp(plane(g, 0), -4, 3)), 0.1), th = plane(g, 1), a = nt_mul(mg, nt_cos(th)), b = nt_mul(mg, nt_sin(th));
            nt fy, fx, fr;
            frame(geo, h4, w4, 4, &fy, &fx, &fr);
            o->gy = nt_add(nt_mul(a, fy), nt_mul(b, fx)), o->gx = nt_sub(nt_mul(a, fx), nt_mul(b, fy));
            o->slip = plane(head(p, nt_detach(h), 1, NT_SL_ZERO, "slip"), 0);
        }
    }
    o->lines = nt_pixel_shuffle(head(p, h, 2 * fo * fo, NT_SL_NORMAL, "lines"), (int[]){fo, fo});
    o->u = nt_poisson2(o->gy, o->gx);
}

void nt_slice_wt_defaults(nt_slice_wt *w) { *w = (nt_slice_wt){1, 0.05, 0.05, 0.01, 0.2}; }

static nt softplus(nt x) { return nt_add(nt_relu(x), nt_log(nt_adds(nt_exp(nt_neg(nt_abs(x))), 1))); }
static nt part(nt x, int ax, int64_t a, int64_t n)   /* rows (ax 0) or columns a .. a + n - 1 of [H][W] */
{
    int64_t lo[2] = {0, 0}, hi[2] = {nt_dim(x, 0), nt_dim(x, 1)};
    lo[ax] = a, hi[ax] = a + n;
    return nt_slice(x, lo, hi);
}
static nt slope_term(nt g, int ax, nt t, nt w, int lag, nt dz)   /* the steps summed over lag cells against the truth's rise */
{
    const int64_t n = nt_dim(t, ax) - lag, H = nt_dim(t, 0), W = nt_dim(t, 1);
    int k[2] = {1, 1};
    k[ax] = lag;
    nt s = nt_muls(nt_avg_pool(nt_reshape(g, 4, (int64_t[]){1, 1, H, W}), k, (int[]){1, 1}, nullptr), lag);
    s = part(nt_reshape(s, 2, (int64_t[]){nt_dim(s, 2), nt_dim(s, 3)}), ax, 0, n);
    nt T = nt_sub(part(t, ax, lag, n), part(t, ax, 0, n)), q = nt_min(part(w, ax, lag, n), part(w, ax, 0, n));
    nt e = nt_div(nt_relu(nt_sub(nt_abs(nt_sub(s, T)), dz)), nt_adds(nt_abs(T), 0.03 * lag));
    return nt_div(nt_sum_all(nt_mul(e, q)), nt_max(nt_sum_all(q), nt_const(1)));
}
nt nt_slice_losses(const nt_slice_out *o, const nt_slice_truth *t, const nt_slice_wt *w, nt_slice_loss *q)
{
    nt_slice_loss l;
    const int64_t H = nt_dim(t->phase, 0), W = nt_dim(t->phase, 1), N = nt_dim(t->i, 0);
    nt c = nt_cast(t->phase, NT_F32), k = nt_cast(nt_lt(c, nt_const(252)), NT_F32), a = nt_muls(c, 2 * PI / 252);
    nt d = nt_add(nt_square(nt_sub(plane(o->lines, 0), nt_cos(a))), nt_square(nt_sub(plane(o->lines, 1), nt_sin(a))));
    (void)H, (void)W;
    l.phase = nt_div(nt_muls(nt_sum_all(nt_mul(d, k)), 0.5), nt_max(nt_sum_all(k), nt_const(1)));
    static const int lag[NT_SL_LAGS] = {2, 8, 24};
    nt dz = nt_reshape(t->dz, 2, (int64_t[]){1, 1});
    l.slope = nt_const(0);
    for (int i = 0; i < NT_SL_LAGS; i++)
        for (int ax = 0; ax < 2; ax++) {
            nt s = slope_term(ax ? o->gx : o->gy, ax, t->t, t->w, lag[i], dz);
            l.slope = nt_add(l.slope, nt_mul(s, nt_reshape(nt_slice(t->lagw, (int64_t[]){i}, (int64_t[]){i + 1}), 0, nullptr)));
        }
    nt p = nt_gather(o->u, t->i), T = nt_gather(t->t, t->i);
    nt dT = nt_sub(nt_reshape(T, 2, (int64_t[]){N, 1}), nt_reshape(T, 2, (int64_t[]){1, N}));
    nt dp = nt_sub(nt_reshape(p, 2, (int64_t[]){N, 1}), nt_reshape(p, 2, (int64_t[]){1, N}));
    l.pair = nt_mean_all(nt_mul(nt_relu(nt_sub(nt_abs(nt_sub(dp, dT)), dz)), nt_rsqrt(nt_adds(nt_abs(dT), 1))));
    /* honest error and slip chance: read what the count got wrong, send nothing back into it */
    nt e = nt_detach(nt_sub(p, T));
    e = nt_abs(nt_sub(e, nt_mean_all(e)));
    nt b = nt_gather(o->err, t->i);
    l.conf = nt_mean_all(nt_add(nt_div(e, b), nt_log(b)));
    nt ds = nt_detach(nt_sub(nt_sub(nt_gather(o->u, t->j), p), nt_sub(nt_gather(t->t, t->j), T)));
    nt y = nt_cast(nt_ge(nt_abs(ds), nt_const(0.5)), NT_F32), z = nt_gather(o->slip, t->i);
    l.slip = nt_div(nt_sum_all(nt_mul(nt_sub(softplus(z), nt_mul(z, y)), t->jw)), nt_max(nt_sum_all(t->jw), nt_const(1)));
    nt loc = nt_muls(l.slope, w->slope), far = nt_muls(l.pair, w->pair), G[2] = {o->gy, o->gx}, gl[2], gf[2];
    nt_grad(loc, 2, G, gl), nt_grad(far, 2, G, gf);
    nt nl = nt_add(nt_sum_all(nt_square(gl[0])), nt_sum_all(nt_square(gl[1]))), nf = nt_add(nt_sum_all(nt_square(gf[0])), nt_sum_all(nt_square(gf[1])));
    l.far = nt_detach(nt_min(nt_const(1), nt_sqrt(nt_div(nl, nt_adds(nf, 1e-30)))));
    nt s = nt_const(0);
    for (int i = 0; i < 2; i++) s = nt_add(s, nt_sum_all(nt_mul(nt_detach(nt_mul(gf[i], l.far)), G[i])));
    s = nt_add(nt_sub(s, nt_detach(s)), nt_detach(far));   /* (the value is the pair term's; only its gradient is cut) */
    if (q) *q = l;
    return nt_add(nt_add(nt_muls(l.phase, w->phase), nt_add(loc, s)), nt_add(nt_muls(l.conf, w->conf), nt_muls(l.slip, w->slip)));
}
