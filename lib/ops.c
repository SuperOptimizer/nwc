/* Spatial ops for [N][C][spatial...] tensors (1 to 3 spatial axes), composed from primitives so every gradient comes from
   the rules in grad.c: unfold / fold (sliding window patches), upsample, pixel shuffle, pooling, and the segmentation
   losses (set-softmax cross entropy, dice). Index and weight tables are built on the host as step inputs. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/nwc.h"

static int nsp(nt x)
{
    const int nd = nt_rank(x) - 2;
    if (nd < 1 || nd > 3) nwc_fail("spatial op: rank %d, want [N][C] and 1 to 3 spatial axes", nt_rank(x));
    return nd;
}

/* window geometry: padded and output extents */
typedef struct { int nd; int64_t N, C, K, P[3], O[3], X[3], k[3], s[3], p[3], d[3]; } win;
static win geom(nt x, const int *k, const int *s, const int *p, const int *d)
{
    win w = {.nd = nsp(x), .N = nt_dim(x, 0), .C = nt_dim(x, 1), .K = 1};
    for (int i = 0; i < w.nd; i++) {
        w.k[i] = k[i], w.s[i] = s ? s[i] : 1, w.p[i] = p ? p[i] : 0, w.d[i] = d ? d[i] : 1;
        w.X[i] = nt_dim(x, 2 + i), w.P[i] = w.X[i] + 2 * w.p[i], w.K *= w.k[i];
        const int64_t span = w.d[i] * (w.k[i] - 1) + 1;
        if (w.P[i] < span) nwc_fail("unfold: window %lld exceeds the padded extent %lld", (long long)span, (long long)w.P[i]);
        w.O[i] = (w.P[i] - span) / w.s[i] + 1;
    }
    return w;
}
static int64_t prod(const int64_t *v, int n)
{
    int64_t r = 1;
    for (int i = 0; i < n; i++) r *= v[i];
    return r;
}

/* the padded tensor's flat index of every element of [N][C][K][O...] */
static nt window_index(const win *w)
{
    const int64_t OV = prod(w->O, w->nd), PV = prod(w->P, w->nd), n = w->N * w->C * w->K * OV;
    int32_t *ix = malloc((size_t)(n ? n : 1) * sizeof *ix);
    if (!ix) nwc_fail("out of memory");
    int64_t f = 0;
    for (int64_t b = 0; b < w->N * w->C; b++)
        for (int64_t t = 0; t < w->K; t++) {
            int64_t kk[3] = {0, 0, 0}, r = t;
            for (int i = w->nd - 1; i >= 0; i--) kk[i] = r % w->k[i], r /= w->k[i];
            for (int64_t o = 0; o < OV; o++, f++) {
                int64_t oo[3] = {0, 0, 0}, q = o, pos = 0;
                for (int i = w->nd - 1; i >= 0; i--) oo[i] = q % w->O[i], q /= w->O[i];
                for (int i = 0; i < w->nd; i++) pos = pos * w->P[i] + oo[i] * w->s[i] + kk[i] * w->d[i];
                ix[f] = (int32_t)(b * PV + pos);
            }
        }
    nt r = nt_input(NT_I32, 1, (int64_t[]){n}, ix);
    free(ix);
    return r;
}

/* x padded by p on every spatial side with value v */
static nt pad_value(nt x, const int *p, double v)
{
    if (!p) return x;
    const int r = nt_rank(x);
    int64_t lo[NT_MAXDIM] = {0}, hi[NT_MAXDIM] = {0};
    int any = 0;
    for (int i = 0; i < r - 2; i++) lo[2 + i] = hi[2 + i] = p[i], any |= p[i] != 0;
    if (!any) return x;
    nt y = nt_pad(x, lo, hi);
    if (v == 0) return y;
    int64_t sh[NT_MAXDIM], n = 1;
    for (int i = 0; i < r; i++) sh[i] = nt_dim(y, i), n *= sh[i];
    float *m = malloc((size_t)n * sizeof *m);
    if (!m) nwc_fail("out of memory");
    for (int64_t f = 0; f < n; f++) {
        int64_t q = f;
        int in = 1;
        for (int i = r - 1; i >= 2; i--) {
            const int64_t c = q % sh[i];
            q /= sh[i];
            in &= c >= p[i - 2] && c < sh[i] - p[i - 2];
        }
        m[f] = in ? 0.0f : 1.0f;
    }
    nt mask = nt_input(NT_F32, r, sh, m);
    free(m);
    return nt_add(y, nt_muls(mask, v));
}

static nt unfold5(nt x, const win *w, const int *p, double padv)
{
    nt g = nt_gather(pad_value(x, p, padv), window_index(w));
    int64_t sh[NT_MAXDIM] = {w->N, w->C, w->K};
    for (int i = 0; i < w->nd; i++) sh[3 + i] = w->O[i];
    return nt_reshape(g, 3 + w->nd, sh);
}

nt nt_unfold(nt x, const int *k, const int *stride, const int *pad, const int *dil)
{
    const win w = geom(x, k, stride, pad, dil);
    nt u = unfold5(x, &w, pad, 0);
    int64_t sh[NT_MAXDIM] = {w.N, w.C * w.K};
    for (int i = 0; i < w.nd; i++) sh[2 + i] = w.O[i];
    return nt_reshape(u, 2 + w.nd, sh);
}

nt nt_fold(nt cols, const int64_t *out, const int *k, const int *stride, const int *pad, const int *dil)
{
    const int nd = nsp(cols);
    int64_t xs[NT_MAXDIM] = {nt_dim(cols, 0), 0}, K = 1;
    for (int i = 0; i < nd; i++) K *= k[i];
    if (nt_dim(cols, 1) % K) nwc_fail("fold: %lld channels are not a multiple of the %lld taps", (long long)nt_dim(cols, 1), (long long)K);
    xs[1] = nt_dim(cols, 1) / K;
    for (int i = 0; i < nd; i++) xs[2 + i] = out[i];
    nt proto = nt_full(NT_F32, 2 + nd, xs, 0);
    const win w = geom(proto, k, stride, pad, dil);
    for (int i = 0; i < nd; i++)
        if (w.O[i] != nt_dim(cols, 2 + i))
            nwc_fail("fold: axis %d has %lld windows, the output size gives %lld", i, (long long)nt_dim(cols, 2 + i), (long long)w.O[i]);
    nt s = nt_scatter_add(window_index(&w), nt_reshape(cols, 1, (int64_t[]){-1}), w.N * w.C * prod(w.P, nd));
    int64_t sh[NT_MAXDIM] = {w.N, w.C}, lo[NT_MAXDIM] = {0}, hi[NT_MAXDIM] = {w.N, w.C};
    for (int i = 0; i < nd; i++) sh[2 + i] = w.P[i], lo[2 + i] = w.p[i], hi[2 + i] = w.p[i] + w.X[i];
    return nt_slice(nt_reshape(s, 2 + nd, sh), lo, hi);
}

/* ---- pooling: window taps reduced over the tap axis; max pads with -1e30, avg counts the padding ---- */
static nt pool(nt x, const int *k, const int *s, const int *p, int is_max)
{
    /* non-overlapping windows tiling x (stride = k, no pad): a reshape to [N][C][d0 / k0][k0]... and a reduction over the k
       axes, index arithmetic only (the gather below builds an index table on the host every step) */
    const int nd = nsp(x);
    int tile = 1;
    for (int i = 0; i < nd; i++) tile &= (!s || s[i] == k[i]) && (!p || !p[i]) && nt_dim(x, 2 + i) % k[i] == 0;
    if (tile) {
        int64_t sh[NT_MAXDIM] = {nt_dim(x, 0), nt_dim(x, 1)}, o[NT_MAXDIM] = {nt_dim(x, 0), nt_dim(x, 1)};
        unsigned ax = 0;
        for (int i = 0; i < nd; i++) {
            sh[2 + 2 * i] = nt_dim(x, 2 + i) / k[i], sh[3 + 2 * i] = k[i], o[2 + i] = sh[2 + 2 * i];
            ax |= 1u << (3 + 2 * i);
        }
        nt v = nt_reshape(x, 2 + 2 * nd, sh);
        return nt_reshape(is_max ? nt_amax(v, ax, 0) : nt_mean(v, ax, 0), 2 + nd, o);
    }
    /* a window over several axes: one pass an axis (max and the zero-padded mean are separable): k0 + k1 + k2 taps, not their
       product (a 25^3 mean was 15625 strided views summed in one kernel, ~317 KB of lifted offsets: mcc refused it) */
    int nax = 0;
    for (int i = 0; i < nd; i++) nax += k[i] > 1 || (s && s[i] > 1) || (p && p[i]);
    if (nax > 1) {
        for (int i = 0; i < nd; i++) {
            if (!(k[i] > 1 || (s && s[i] > 1) || (p && p[i]))) continue;
            int kk[3] = {1, 1, 1}, ss[3] = {1, 1, 1}, pp[3] = {0, 0, 0};
            kk[i] = k[i], ss[i] = s ? s[i] : k[i], pp[i] = p ? p[i] : 0;
            x = pool(x, kk, ss, pp, is_max);
        }
        return x;
    }
    /* otherwise the K taps as strided views of x padded (max: by -1e30, from per-axis masks; avg: by 0, the padding counted),
       combined by max or summed: index arithmetic again, no table (the gather of window_index built one of N C K O entries
       on the host every step: 3.6 s a step for a ResNet stem's 3^3 / 2 pool of 64 x 48 x 128 x 128) */
    const win w = geom(x, k, s ? s : k, p, nullptr);
    int64_t lo[NT_MAXDIM] = {0}, hi[NT_MAXDIM] = {0}, ps[NT_MAXDIM] = {1, 1};
    for (int i = 0; i < nd; i++) {
        const int64_t need = (w.k[i] - 1) + w.s[i] * w.O[i];   /* the last tap's strided span */
        lo[2 + i] = w.p[i], hi[2 + i] = need > w.P[i] ? need - w.X[i] - w.p[i] : w.p[i];
        ps[2 + i] = w.X[i] + lo[2 + i] + hi[2 + i];
    }
    nt y = nt_pad(x, lo, hi);
    if (is_max) {
        nt m = nullptr;
        for (int i = 0; i < nd; i++) {
            if (!lo[2 + i] && !hi[2 + i]) continue;
            float *v = calloc((size_t)ps[2 + i], sizeof *v);
            for (int64_t j = 0; j < ps[2 + i]; j++) v[j] = j < lo[2 + i] || j >= lo[2 + i] + w.X[i] ? -1e30f : 0.0f;
            int64_t sh[NT_MAXDIM];
            for (int a = 0; a < 2 + nd; a++) sh[a] = a == 2 + i ? ps[2 + i] : 1;
            nt t = nt_input(NT_F32, 2 + nd, sh, v);
            free(v);
            m = m ? nt_min(m, t) : t;
        }
        if (m) y = nt_add(y, m);
    }
    nt r = nullptr;
    for (int64_t t = 0; t < w.K; t++) {
        int64_t kk[3] = {0, 0, 0}, q = t, a[NT_MAXDIM] = {0}, b[NT_MAXDIM] = {w.N, w.C};
        for (int i = nd - 1; i >= 0; i--) kk[i] = q % w.k[i], q /= w.k[i];
        for (int i = 0; i < nd; i++) a[2 + i] = kk[i], b[2 + i] = kk[i] + w.s[i] * w.O[i];
        nt v = nt_slice(y, a, b);   /* [N][C][s O...], then every s-th */
        int64_t sh[NT_MAXDIM] = {w.N, w.C}, c0[NT_MAXDIM] = {0}, c1[NT_MAXDIM] = {w.N, w.C}, o[NT_MAXDIM] = {w.N, w.C};
        for (int i = 0; i < nd; i++) sh[2 + 2 * i] = c1[2 + 2 * i] = o[2 + i] = w.O[i], sh[3 + 2 * i] = w.s[i], c1[3 + 2 * i] = 1;
        v = nt_reshape(nt_slice(nt_reshape(v, 2 + 2 * nd, sh), c0, c1), 2 + nd, o);
        r = !r ? v : is_max ? nt_max(r, v) : nt_add(r, v);
    }
    return is_max ? r : nt_muls(r, 1.0 / (double)w.K);
}
nt nt_max_pool(nt x, const int *k, const int *stride, const int *pad) { return pool(x, k, stride, pad, 1); }
nt nt_avg_pool(nt x, const int *k, const int *stride, const int *pad) { return pool(x, k, stride, pad, 0); }

/* ---- upsample ---- */
nt nt_upsample_nearest(nt x, const int *scale)
{
    const int nd = nsp(x);
    int64_t a[NT_MAXDIM] = {nt_dim(x, 0), nt_dim(x, 1)}, b[NT_MAXDIM] = {nt_dim(x, 0), nt_dim(x, 1)}, o[NT_MAXDIM] = {nt_dim(x, 0), nt_dim(x, 1)};
    int r = 2;
    for (int i = 0; i < nd; i++) {   /* [N][C][d0][1][d1][1].. expanded to [d0][s0][d1][s1].. */
        a[r] = nt_dim(x, 2 + i), b[r] = nt_dim(x, 2 + i), a[r + 1] = 1, b[r + 1] = scale[i];
        o[2 + i] = nt_dim(x, 2 + i) * scale[i];
        r += 2;
    }
    return nt_reshape(nt_expand(nt_reshape(x, r, a), r, b), 2 + nd, o);
}

/* the [in][out] matrix taking one axis to its interpolated resampling */
static nt interp_matrix(int64_t in, int64_t out, int align)
{
    float *m = calloc((size_t)(in * out), sizeof *m);
    if (!m) nwc_fail("out of memory");
    for (int64_t o = 0; o < out; o++) {
        double src = align ? (out > 1 ? (double)o * (double)(in - 1) / (double)(out - 1) : 0)
                           : ((double)o + 0.5) * (double)in / (double)out - 0.5;
        if (src < 0) src = 0;
        int64_t i0 = (int64_t)floor(src);
        if (i0 > in - 1) i0 = in - 1;
        const int64_t i1 = i0 + 1 < in ? i0 + 1 : i0;
        const double f = src - (double)i0;
        m[i0 * out + o] += (float)(1 - f), m[i1 * out + o] += (float)f;
    }
    nt r = nt_input(NT_F32, 2, (int64_t[]){in, out}, m);
    free(m);
    return r;
}
/* x[lo, hi) along axis a */
static nt axslice(nt x, int a, int64_t lo, int64_t hi)
{
    int64_t s[NT_MAXDIM] = {0}, e[NT_MAXDIM];
    for (int i = 0; i < nt_rank(x); i++) e[i] = nt_dim(x, i);
    s[a] = lo, e[a] = hi;
    return nt_slice(x, s, e);
}
/* 2x linear along axis a, align_corners 0: out[2j] = 3/4 x[j] + 1/4 x[j - 1], out[2j + 1] = 3/4 x[j] + 1/4 x[j + 1], the
   neighbours clamped at the ends. With u the nearest upsampling (u[z] = x[z / 2]): out[z] = wp[z] u[z - 1] + wn[z] u[z + 1],
   the shifts zero-padded, wp = 1/4 (3/4) and wn = 3/4 (1/4) at an even (odd) z, 1 at the ends - two reads of x an axis, 8 for a 3D upsample, all
   index arithmetic fused into its consumer (a conv's staging, the kernel writing a concat), not a matmul with a transpose either
   side (n2i's decoder: ~100 ms a 128x512^2 tile at 1.4-7.7x their floors). (The first form, x and its shifts times
   per-position weights then interleaved, read x 4 times an axis, 64 for 3D: 6.3x its floor.) The default (NWC_UP_FUSE=0: the matmuls; the precision
   table keys both graphs). In a training step its concat is stored by its producer, not staged (grad.c: the weight gradient would
   evaluate it again) */
static nt up2(nt x, int a)
{
    const int r = nt_rank(x);
    const int64_t n = nt_dim(x, a), m = 2 * n;
    int64_t sh[NT_MAXDIM], ex[NT_MAXDIM], o[NT_MAXDIM], ws[NT_MAXDIM];
    for (int i = 0, j = 0; i < r; i++) {
        sh[j] = ex[j] = nt_dim(x, i), j++;
        if (i == a) sh[j] = 1, ex[j] = 2, j++;
        o[i] = nt_dim(x, i) * (i == a ? 2 : 1), ws[i] = i == a ? m : 1;
    }
    nt u = nt_reshape(nt_expand(nt_reshape(x, r + 1, sh), r + 1, ex), r, o);
    if (n == 1) return u;
    /* (the shifts zero-padded, one read each, the ends' weights 1: out[0] = u[1], out[m - 1] = u[m - 2]; a concat of the edge
       slice, evaluated branch free, read both pieces) */
    int64_t z0[NT_MAXDIM] = {0}, z1[NT_MAXDIM] = {0};
    z1[a] = 1;
    nt p = nt_pad(axslice(u, a, 0, m - 1), z1, z0), q = nt_pad(axslice(u, a, 1, m), z0, z1);
    float *w = malloc(sizeof *w * (size_t)(2 * m));
    if (!w) nwc_fail("out of memory");
    for (int64_t z = 0; z < m; z++) w[z] = z & 1 ? 0.75f : 0.25f, w[m + z] = z & 1 ? 0.25f : 0.75f;
    w[m - 1] = 1.0f, w[m] = 1.0f;
    nt wp = nt_input(NT_F32, r, ws, w), wn = nt_input(NT_F32, r, ws, w + m);
    free(w);
    return nt_add(nt_mul(p, wp), nt_mul(q, wn));
}
nt nt_upsample_linear(nt x, const int64_t *size, int align_corners)
{
    const int nd = nsp(x);
    for (int i = 0; i < nd; i++) {
        const int a = 2 + i;
        if (size[i] == nt_dim(x, a)) continue;
        if (!align_corners && size[i] == 2 * nt_dim(x, a) && !(getenv("NWC_UP_FUSE") && !strcmp(getenv("NWC_UP_FUSE"), "0"))) {
            x = up2(x, a);
            continue;
        }
        x = nt_transpose(nt_matmul(nt_transpose(x, a, -1), interp_matrix(nt_dim(x, a), size[i], align_corners)), a, -1);
    }
    return x;
}

/* ---- pixel / voxel shuffle: [N][C r^nd][s...] <-> [N][C][s r...] ---- */
nt nt_pixel_shuffle(nt x, const int *r)
{
    const int nd = nsp(x);
    int64_t R = 1, sh[NT_MAXDIM] = {nt_dim(x, 0)}, o[NT_MAXDIM] = {nt_dim(x, 0)};
    for (int i = 0; i < nd; i++) R *= r[i];
    if (nt_dim(x, 1) % R) nwc_fail("pixel_shuffle: %lld channels, factor %lld", (long long)nt_dim(x, 1), (long long)R);
    const int64_t C = nt_dim(x, 1) / R;
    sh[1] = C, o[1] = C;
    for (int i = 0; i < nd; i++) sh[2 + i] = r[i], sh[2 + nd + i] = nt_dim(x, 2 + i), o[2 + i] = nt_dim(x, 2 + i) * r[i];
    int perm[NT_MAXDIM] = {0, 1};
    for (int i = 0; i < nd; i++) perm[2 + 2 * i] = 2 + nd + i, perm[3 + 2 * i] = 2 + i;
    return nt_reshape(nt_permute(nt_reshape(x, 2 + 2 * nd, sh), perm), 2 + nd, o);
}
nt nt_pixel_unshuffle(nt x, const int *r)
{
    const int nd = nsp(x);
    int64_t sh[NT_MAXDIM] = {nt_dim(x, 0), nt_dim(x, 1)}, o[NT_MAXDIM] = {nt_dim(x, 0), nt_dim(x, 1)};
    for (int i = 0; i < nd; i++) {
        if (nt_dim(x, 2 + i) % r[i]) nwc_fail("pixel_unshuffle: axis %d of %lld, factor %d", i, (long long)nt_dim(x, 2 + i), r[i]);
        sh[2 + 2 * i] = nt_dim(x, 2 + i) / r[i], sh[3 + 2 * i] = r[i];
        o[1] *= r[i], o[2 + i] = nt_dim(x, 2 + i) / r[i];
    }
    int perm[NT_MAXDIM] = {0, 1};   /* [N][C][s0][r0][s1][r1].. -> [N][C][r0][r1]..[s0][s1].. */
    for (int i = 0; i < nd; i++) perm[2 + i] = 3 + 2 * i, perm[2 + nd + i] = 2 + 2 * i;
    return nt_reshape(nt_permute(nt_reshape(x, 2 + 2 * nd, sh), perm), 2 + nd, o);
}

/* ---- losses ---- */
/* class bits (I32 [...], bit c set: class c allowed) to a real 0 / 1 mask [..., classes]; classes <= 24 are exact in a float */
nt nt_set_mask(nt bits, int64_t classes)
{
    if (classes > 24) nwc_fail("nt_set_mask: %lld classes, at most 24 fit exactly", (long long)classes);
    const int r = nt_rank(bits);
    int64_t sh[NT_MAXDIM];
    for (int i = 0; i < r; i++) sh[i] = nt_dim(bits, i);
    sh[r] = 1;
    float *pw = malloc((size_t)classes * sizeof *pw);
    if (!pw) nwc_fail("out of memory");
    for (int64_t c = 0; c < classes; c++) pw[c] = (float)ldexp(1.0, -(int)c);
    nt v = nt_mul(nt_cast(nt_reshape(bits, r + 1, sh), NT_F32), nt_input(NT_F32, 1, (int64_t[]){classes}, pw));
    free(pw);
    return nt_sub(nt_floor(v), nt_muls(nt_floor(nt_muls(v, 0.5)), 2));
}

/* -log of the probability mass the softmax puts on the allowed classes: logsumexp(all) - logsumexp(allowed). One allowed
   class is plain cross entropy. Per-item loss [...]; an item with nothing allowed is not meaningful. */
nt nt_set_cross_entropy(nt logits, nt allowed)
{
    nt sel = nt_where(nt_gt(allowed, nt_const(0.5)), logits, nt_const(-1e30));
    return nt_sub(nt_logsumexp(logits, -1, 0), nt_logsumexp(sel, -1, 0));
}

/* soft dice over every element (the batch), weighted by w (null: 1): 1 - (2 sum(p t w) + eps) / (sum(p w) + sum(t w) + eps) */
nt nt_dice_loss(nt p, nt t, nt w, double eps)
{
    if (w) p = nt_mul(p, w), t = nt_mul(t, w);
    nt inter = nt_sum_all(nt_mul(p, t));
    nt den = nt_add(nt_sum_all(p), nt_sum_all(t));
    return nt_sub(nt_const(1), nt_div(nt_adds(nt_muls(inter, 2), eps), nt_adds(den, eps)));
}

/* ---- atan2 ----
   The value without gradient: the smaller of |y|, |x| over the larger, brought under tan(pi / 8), an odd polynomial (Cephes' atanf:
   2e-8 of the angle), then the octants put back. The gradient is a term t - detach(t), t = y x0 / r^2 - x y0 / r^2: 0 in value,
   exact in slope. */
nt nt_atan2(nt y, nt x)
{
    nt y0 = nt_detach(y), x0 = nt_detach(x), ay = nt_abs(y0), ax = nt_abs(x0), hi = nt_max(ax, ay), lo = nt_min(ax, ay);
    nt q = nt_div(lo, nt_max(hi, nt_const(1e-37))), big = nt_gt(q, nt_const(0.4142135623730950));
    q = nt_where(big, nt_div(nt_adds(q, -1), nt_adds(q, 1)), q);
    nt z = nt_square(q), p = nt_adds(nt_mul(nt_adds(nt_mul(nt_adds(nt_muls(z, 8.05374449538e-2), -1.38776856032e-1), z), 1.99777106478e-1), z), -3.33329491539e-1);
    nt a = nt_add(nt_add(nt_mul(nt_mul(p, z), q), q), nt_where(big, nt_const(0.78539816339744831), nt_const(0)));
    a = nt_where(nt_gt(ay, ax), nt_sub(nt_const(1.5707963267948966), a), a);
    a = nt_where(nt_lt(x0, nt_const(0)), nt_sub(nt_const(3.1415926535897932), a), a);
    a = nt_where(nt_lt(y0, nt_const(0)), nt_neg(a), a);
    /* (x0 / r^2 as (x0 / hi) / hi / (1 + (lo / hi)^2): r^2 itself leaves f32's range at 1e19 and 1e-19) */
    nt h = nt_where(nt_gt(hi, nt_const(0)), nt_recip(nt_max(hi, nt_const(1e-37))), nt_const(0));
    nt s = nt_div(h, nt_adds(nt_square(nt_mul(lo, h)), 1));
    nt t = nt_sub(nt_mul(y, nt_mul(nt_mul(x0, h), s)), nt_mul(x, nt_mul(nt_mul(y0, h), s)));
    return nt_add(a, nt_sub(t, nt_detach(t)));
}

/* ---- grid sampling (torch.nn.functional.grid_sample, 3D, bilinear) ----
   vol [N][C][D][H][W], grid [N][P][3] holding (x, y, z) in [-1, 1] (torch's order): out [N][C][P]. align_corners as torch's
   (1: -1 and 1 are the corner voxels' centres; 0: their outer edges); padding NT_PAD_ZEROS (corners outside read 0) or
   NT_PAD_BORDER (coordinates clipped into the volume, their gradient 0 where clipped). Eight gathers of the flat volume,
   weighted by the trilinear fractions: the gradient reaches vol through the gathers (scatter-adds) and grid through the
   fractions, as torch's backward. */
static nt ici(int64_t v) { return nt_full(NT_I32, 0, nullptr, (double)v); }
nt nt_grid_sample(nt vol, nt grid, int align_corners, int padding)
{
    if (nt_rank(vol) != 5 || nt_rank(grid) != 3 || nt_dim(grid, 2) != 3 || nt_dim(grid, 0) != nt_dim(vol, 0))
        nwc_fail("nt_grid_sample: vol [N][C][D][H][W], grid [N][P][3]");
    const int64_t N = nt_dim(vol, 0), C = nt_dim(vol, 1), P = nt_dim(grid, 1), lim[3] = {nt_dim(vol, 2), nt_dim(vol, 3), nt_dim(vol, 4)};
    const int64_t S = lim[0] * lim[1] * lim[2];
    if (N * C * S >= INT32_MAX) nwc_fail("nt_grid_sample: a volume of %lld elements needs 64-bit indices", (long long)(N * C * S));
    nt co[3][2], cw[3][2];   /* per axis (z y x) and corner: clamped index [N][1][P], weight */
    for (int ax = 0; ax < 3; ax++) {
        const int gi = 2 - ax;   /* grid holds x y z */
        const double n = (double)lim[ax];
        nt g = nt_reshape(nt_slice(grid, (int64_t[]){0, 0, gi}, (int64_t[]){N, P, gi + 1}), 3, (int64_t[]){N, 1, P});
        nt c = align_corners ? nt_muls(nt_adds(g, 1), 0.5 * (n - 1)) : nt_adds(nt_muls(nt_adds(g, 1), 0.5 * n), -0.5);
        if (padding == NT_PAD_BORDER) c = nt_clamp(c, 0, n - 1);
        nt fl = nt_floor(c), fr = nt_sub(c, fl), i0 = nt_cast(fl, NT_I32);
        for (int q = 0; q < 2; q++) {
            nt ia = q ? nt_add(i0, ici(1)) : i0;
            nt w = q ? fr : nt_sub(nt_const(1), fr);
            if (padding != NT_PAD_BORDER)
                w = nt_mul(w, nt_cast(nt_mul(nt_cast(nt_ge(ia, ici(0)), NT_I32), nt_cast(nt_lt(ia, ici(lim[ax])), NT_I32)), NT_F32));
            co[ax][q] = nt_min(nt_max(ia, ici(0)), ici(lim[ax] - 1));
            cw[ax][q] = w;
        }
    }
    nt flat = nt_reshape(vol, 1, (int64_t[]){N * C * S});
    nt base = nt_add(nt_mul(nt_reshape(nt_arange(N), 3, (int64_t[]){N, 1, 1}), ici(C * S)),
                     nt_mul(nt_reshape(nt_arange(C), 3, (int64_t[]){1, C, 1}), ici(S)));   /* [N][C][1] */
    nt out = nullptr;
    for (int q = 0; q < 8; q++) {
        const int qz = q >> 2, qy = (q >> 1) & 1, qx = q & 1;
        nt sp = nt_add(nt_mul(nt_add(nt_mul(co[0][qz], ici(lim[1])), co[1][qy]), ici(lim[2])), co[2][qx]);   /* [N][1][P] */
        nt term = nt_mul(nt_gather(flat, nt_add(base, sp)), nt_mul(cw[0][qz], nt_mul(cw[1][qy], cw[2][qx])));
        out = out ? nt_add(out, term) : term;
    }
    return out;
}
