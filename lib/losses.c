/* The special losses the Vesuvius nets train with (docs/nets.md, "Ops nwc lacks"), as compositions of nt ops (so their
   gradients come from grad.c), each written after its source and matched to it numerically in lib/losses_test.c:
   - soft BCE + soft dice per (sample, channel): ufsm src/nn_loss.cu loss_stats_k / loss_fin_k, gradient nn_common.cuh loss_grad_v;
   - phasor targets: ufsm src/nn_elem.cu phase_tg_k; n n^T / density targets from the phase gradient: nn_elem.cu unwrap_tg_k;
   - wind4 (gauge-free winding mod 4, best of four quarter turns per component): nn_loss.cu w4_stats_k / w4_fin_k / w4_grad_k;
   - count loss along sheet-normal segments: nn_loss.cu count_seg_k / count_sum_k;
   - phase wavenumber (pair rotation) loss: nn_loss.cu pgrad_k;
   - shift-invariant per-component Huber phase loss and density loss: ufsm src/nn_vwt.cu vt_losses (k_loss1..3);
   - shift-invariant Huber of a residual (multiview consistency): ufsm src/vwt_mv.c vt_multiview.
   Phase labels are bytes: 0..251 one turn (PHASE_PERIOD 252), 252.. unknown (ufsm src/band.h). */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "../src/nwc.h"

static nt real(nt x) { return nt_type(x) == NT_F32 ? x : nt_cast(x, NT_F32); }
static nt b2f(nt c) { return nt_cast(c, NT_F32); }
static nt flat(nt x) { return nt_reshape(x, 1, (int64_t[]){-1}); }
/* softplus(x) = max(x, 0) + log(1 + exp(-|x|)) */
static nt softplus(nt x) { return nt_add(nt_relu(x), nt_log(nt_adds(nt_exp(nt_neg(nt_abs(x))), 1))); }
/* round to nearest of v (>= 0); the bias keeps exact halves computed as k + 0.5 - tiny on the upper side, as __float2int_rn does
   for the exact halves of sincospif */
static nt rnd(nt v) { return nt_floor(nt_adds(v, 0.5 + 1e-4)); }
/* a target in [0, 1] stored as a byte and read back as t / 255 */
static nt q255(nt v) { return nt_muls(rnd(nt_muls(nt_clamp(v, 0, 1), 255)), 1.0 / 255); }
static nt huber(nt r, double d)
{
    nt a = nt_abs(r);
    return nt_where(nt_le(a, nt_const(d)), nt_muls(nt_square(r), 0.5), nt_muls(nt_adds(a, -0.5 * d), d));
}
/* a / b where b > 0, else 0 (b >= 0) */
static nt sdiv(nt a, nt b) { return nt_div(a, nt_max(b, nt_const(1e-30))); }
/* [N][...] -> [N][1][...] */
static nt chan1(nt x)
{
    int64_t sh[NT_MAXDIM];
    sh[0] = nt_dim(x, 0), sh[1] = 1;
    for (int i = 1; i < nt_rank(x); i++) sh[i + 1] = nt_dim(x, i);
    return nt_reshape(x, nt_rank(x) + 1, sh);
}
/* the wrapped difference of phase codes a - b in (-126, 126] (nn_elem.cu phase_diff) */
static nt pdiff(nt a, nt b)
{
    nt d = nt_sub(a, b);
    d = nt_sub(d, nt_muls(b2f(nt_gt(d, nt_const(126))), 252));
    return nt_add(d, nt_muls(b2f(nt_le(d, nt_const(-126))), 252));
}

nt nt_soft_bce_dice(nt x, nt t, nt m, double pos_w, double dice_w)
{
    const int r = nt_rank(x);
    if (r < 3) nwc_fail("nt_soft_bce_dice: logits [N][C][spatial...]");
    t = real(t);
    nt mw = m ? nt_expand(chan1(real(m)), r, x->shape) : nt_full(NT_F32, r, x->shape, 1);
    nt sel = b2f(nt_gt(mw, nt_const(0)));
    unsigned sp = 0;
    for (int i = 2; i < r; i++) sp |= 1u << i;
    nt spp = softplus(x), s = nt_sigmoid(x);
    /* pw p softplus(-x) + (1 - p) softplus(x), softplus(-x) = softplus(x) - x */
    nt bce = nt_add(nt_muls(nt_mul(t, nt_sub(spp, x)), pos_w), nt_mul(nt_sub(nt_const(1), t), spp));
    nt nm = nt_sum(mw, sp, 0), B = nt_sum(nt_mul(mw, bce), sp, 0);
    nt Ssp = nt_sum(nt_mul(sel, nt_mul(s, t)), sp, 0), Ss = nt_sum(nt_mul(sel, s), sp, 0), Sp = nt_sum(nt_mul(sel, t), sp, 0);
    nt act = b2f(nt_ge(nm, nt_const(1)));
    nt dice = nt_sub(nt_const(1), nt_div(nt_adds(nt_muls(Ssp, 2), 1), nt_adds(nt_add(Ss, Sp), 1)));
    nt per = nt_add(nt_div(B, nt_max(nm, nt_const(1))), nt_muls(dice, dice_w));
    return nt_div(nt_sum_all(nt_mul(act, per)), nt_max(nt_sum_all(act), nt_const(1)));
}

nt nt_phasor_targets(nt phase, nt *mask)
{
    nt p = real(phase), known = b2f(nt_lt(p, nt_const(252)));
    nt a = nt_muls(p, M_PI / 126);
    nt tc = nt_mul(known, nt_muls(rnd(nt_adds(nt_muls(nt_cos(a), 127.5), 127.5)), 1.0 / 255));
    nt ts = nt_mul(known, nt_muls(rnd(nt_adds(nt_muls(nt_sin(a), 127.5), 127.5)), 1.0 / 255));
    if (mask) *mask = known;
    return nt_concat(2, (nt[]){chan1(tc), chan1(ts)}, 1);
}

nt nt_unwrap_targets(nt phase, int s, double dscale, int code, double um, double packed_um, double packed_w, nt *mask)
{
    if (nt_rank(phase) != 4) nwc_fail("nt_unwrap_targets: phase [N][D][H][W]");
    const int64_t N = nt_dim(phase, 0), D = nt_dim(phase, 1), H = nt_dim(phase, 2), W = nt_dim(phase, 3);
    if (s < 1 || D <= 2 * s || H <= 2 * s || W <= 2 * s) nwc_fail("nt_unwrap_targets: window too small for s %d", s);
    nt p = real(phase);
    /* the interior [s, n - s) of each spatial axis, and its neighbours at +-s along axis a */
    const int64_t lo[4] = {0, s, s, s}, hi[4] = {N, D - s, H - s, W - s};
    nt c = nt_slice(p, lo, hi), nb[6];
    for (int a = 0; a < 3; a++)
        for (int sg = 0; sg < 2; sg++) {
            int64_t l2[4], h2[4];
            memcpy(l2, lo, sizeof l2), memcpy(h2, hi, sizeof h2);
            l2[a + 1] += sg ? -s : s, h2[a + 1] += sg ? -s : s;
            nb[2 * a + sg] = nt_slice(p, l2, h2);
        }
    nt ok = b2f(nt_lt(c, nt_const(252)));
    for (int k = 0; k < 6; k++) ok = nt_mul(ok, b2f(nt_lt(nb[k], nt_const(252))));
    const double sc = 1.0 / (2.0 * s * 252.0);
    nt g[3];
    for (int a = 0; a < 3; a++) g[a] = nt_muls(pdiff(nb[2 * a], nb[2 * a + 1]), sc);
    nt rho = nt_sqrt(nt_add(nt_add(nt_square(g[0]), nt_square(g[1])), nt_square(g[2])));
    ok = nt_mul(ok, b2f(nt_ge(rho, nt_const(1e-3))));
    nt ir = nt_recip(nt_max(rho, nt_const(1e-3)));
    nt nz = nt_mul(g[0], ir), ny = nt_mul(g[1], ir), nx = nt_mul(g[2], ir), xd = nt_muls(rho, dscale);
    nt c7[7] = {nt_square(nz), nt_square(ny), nt_square(nx), nt_adds(nt_mul(nz, ny), 0.5), nt_adds(nt_mul(nz, nx), 0.5),
                nt_adds(nt_mul(ny, nx), 0.5), code ? nt_div(xd, nt_adds(xd, 1)) : nt_min(xd, nt_const(1))};
    const int64_t plo[4] = {0, s, s, s}, phi_[4] = {0, s, s, s}, plo5[5] = {0, 0, s, s, s}, phi5[5] = {0, 0, s, s, s};
    for (int k = 0; k < 7; k++) c7[k] = chan1(nt_mul(ok, q255(c7[k])));
    nt t = nt_pad(nt_concat(7, c7, 1), plo5, phi5);
    if (mask) {
        nt w = ok;
        if (packed_w > 1) {   /* packed_wt: 1 at a spacing um / rho >= packed_um, up to packed_w at packed_um / 2 */
            nt spc = nt_div(nt_const(um), nt_max(rho, nt_const(1e-3)));
            nt f = nt_clamp(nt_muls(nt_adds(nt_neg(spc), packed_um), 1 / (0.5 * packed_um)), 0, 1);
            w = nt_mul(ok, nt_min(nt_const(255), rnd(nt_adds(nt_muls(f, packed_w - 1), 1))));
        }
        *mask = nt_pad(w, plo, phi_);
    }
    return t;
}

nt nt_wind4_loss(nt la, nt lb, nt w4, nt comp, nt m)
{
    nt a = flat(la), b = flat(lb), t = flat(real(w4)), c = flat(real(comp));
    nt mw = m ? flat(real(m)) : nt_full(NT_F32, 1, (int64_t[]){nt_numel(a)}, 1);
    nt valid = b2f(nt_gt(mw, nt_const(0)));
    valid = nt_mul(valid, nt_mul(b2f(nt_lt(c, nt_const(255))), b2f(nt_lt(t, nt_const(252)))));
    nt w = nt_mul(mw, valid);
    nt th = nt_muls(t, 2 * M_PI / 252), ct = nt_cos(th), st = nt_sin(th);
    nt S = nt_sum_all(nt_mul(w, nt_sub(nt_add(softplus(a), softplus(b)), nt_muls(nt_add(a, b), 0.5))));
    nt X = nt_mul(nt_muls(w, 0.5), nt_add(nt_mul(a, ct), nt_mul(b, st)));
    nt Y = nt_mul(nt_muls(w, 0.5), nt_sub(nt_mul(b, ct), nt_mul(a, st)));
    nt idx = nt_cast(nt_where(nt_gt(valid, nt_const(0)), c, nt_const(255)), NT_I32);
    nt Xc = nt_reshape(nt_scatter_add(idx, X, 256), 2, (int64_t[]){256, 1});
    nt Yc = nt_reshape(nt_scatter_add(idx, Y, 256), 2, (int64_t[]){256, 1});
    nt R = nt_concat(4, (nt[]){Xc, Yc, nt_neg(Xc), nt_neg(Yc)}, 1);
    nt best = nt_sum_all(nt_amax(R, 2, 0));
    return sdiv(nt_sub(S, best), nt_muls(nt_sum_all(w), 2));
}

nt nt_count_loss(nt dens_logits, nt idx, nt tg, nt valid, double dscale)
{
    nt rho = nt_muls(nt_exp(nt_min(nt_gather(flat(dens_logits), idx), nt_const(20))), 1 / dscale);
    nt tp = nt_sum(rho, 1u << (nt_rank(idx) - 1), 0);
    nt r = nt_abs(nt_log(nt_div(nt_adds(tp, .05), nt_adds(real(tg), .05))));
    nt v = real(valid);
    return sdiv(nt_sum_all(nt_mul(v, r)), nt_sum_all(v));
}

static uint64_t cnt_mix(uint64_t x)
{
    x ^= x >> 30, x *= 0xbf58476d1ce4e5b9ull, x ^= x >> 27, x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
static int cnt_pdiff(int a, int b)
{
    int d = a - b;
    d -= 252 * (d > 126), d += 252 * (d <= -126);
    return d;
}
/* nn_loss.cu count_seg_k without strata (16 tries per segment), on the host */
int nt_count_segments(const uint8_t *ph, int D, int H, int W, int s, int K, int L, uint64_t seed, int32_t *idx, float *tg, float *valid)
{
    const size_t HW = (size_t)H * W, n = (size_t)D * HW;
    int nv = 0;
    for (int k = 0; k < K; k++) {
        int32_t *ik = idx + (size_t)k * (L - 1);
        for (int j = 0; j < L - 1; j++) ik[j] = 0;
        tg[k] = 0, valid[k] = 0;
        uint64_t h = cnt_mix(seed * 0x9e3779b97f4a7c15ull + (uint64_t)k * 0xc2b2ae3d27d4eb4full);
        for (int tries = 0; tries < 16; tries++) {
            h = cnt_mix(h + 0x9e3779b97f4a7c15ull);
            const size_t i0 = (size_t)(h % n);
            const int z = (int)(i0 / HW), y = (int)(i0 / W % H), x = (int)(i0 % W);
            if (ph[i0] >= 252 || z < s || z >= D - s || y < s || y >= H - s || x < s || x >= W - s) continue;
            const size_t sz = (size_t)s * HW, sy = (size_t)s * W;
            const int a[6] = {ph[i0 + sz], ph[i0 - sz], ph[i0 + sy], ph[i0 - sy], ph[i0 + s], ph[i0 - s]};
            int ok = 1;
            for (int q = 0; q < 6; q++) ok &= a[q] < 252;
            if (!ok) continue;
            float g[3] = {(float)cnt_pdiff(a[0], a[1]), (float)cnt_pdiff(a[2], a[3]), (float)cnt_pdiff(a[4], a[5])};
            const float gn = sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
            if (gn < 1e-3f) continue;
            for (int q = 0; q < 3; q++) g[q] /= gn;
            float t = 0.f;
            int prev = ph[i0], ok2 = 1;
            for (int j = 0; j < L && ok2; j++) {
                const int zz = (int)lrintf(z + j * g[0]), yy = (int)lrintf(y + j * g[1]), xx = (int)lrintf(x + j * g[2]);
                if (zz < 0 || zz >= D || yy < 0 || yy >= H || xx < 0 || xx >= W) { ok2 = 0; break; }
                const size_t i = (size_t)zz * HW + (size_t)yy * W + xx;
                const int v = ph[i];
                if (v >= 252) { ok2 = 0; break; }
                if (j) t += cnt_pdiff(v, prev) * (1.f / 252.f);
                if (j < L - 1) ik[j] = (int32_t)i;
                prev = v;
            }
            if (!ok2 || t < .5f) continue;
            tg[k] = t, valid[k] = 1, nv++;
            break;
        }
    }
    return nv;
}

nt nt_phase_pair_loss(nt lc, nt ls, nt i, nt j, nt dW, nt w)
{
    nt c = flat(lc), s = flat(ls);
    nt ar = nt_adds(nt_muls(nt_sigmoid(nt_gather(c, i)), 2), -1), ai = nt_adds(nt_muls(nt_sigmoid(nt_gather(s, i)), 2), -1);
    nt br = nt_adds(nt_muls(nt_sigmoid(nt_gather(c, j)), 2), -1), bi = nt_adds(nt_muls(nt_sigmoid(nt_gather(s, j)), 2), -1);
    nt th = nt_muls(real(dW), 2 * M_PI), ur = nt_cos(th), ui = nt_sin(th);
    nt kr = nt_sub(nt_mul(ar, ur), nt_mul(ai, ui)), ki = nt_neg(nt_add(nt_mul(ar, ui), nt_mul(ai, ur)));   /* conj(a u) */
    nt R = nt_sub(nt_mul(br, kr), nt_mul(bi, ki));
    nt na = nt_adds(nt_sqrt(nt_add(nt_square(ar), nt_square(ai))), 1e-6), nb = nt_adds(nt_sqrt(nt_add(nt_square(br), nt_square(bi))), 1e-6);
    nt ww = real(w);
    nt l = nt_sub(nt_const(1), nt_div(R, nt_adds(nt_mul(na, nb), .05)));
    return sdiv(nt_sum_all(nt_mul(ww, l)), nt_sum_all(ww));
}

/* nn_loss.cu pgrad_k's pair selection for one whole window (z0 = 0, z1 = D), on the host */
int64_t nt_phase_pairs(const uint8_t *ph, const uint8_t *wm, int D, int H, int W, int s, const float *dist, int nd, int mask,
                       int32_t *pi, int32_t *pj, float *dW, float *pw, int64_t cap)
{
    const size_t HW = (size_t)H * W, ns = (size_t)D * HW;
    int64_t np = 0;
    nd = nd < 1 ? 1 : nd > 4 ? 4 : nd;
    for (size_t li = 0; li < ns; li++) {
        const float w = wm[li];
        if (w <= 0.f) continue;
        const int z = (int)(li / HW), y = (int)(li / W % H), x = (int)(li % W);
        const size_t gi = li;
        const int p0 = ph[gi];
        if (p0 >= 252 || z < s || z >= D - s || y < s || y >= H - s || x < s || x >= W - s) continue;
        const size_t sz = (size_t)s * HW, sy = (size_t)s * W;
        const int a6[6] = {ph[gi + sz], ph[gi - sz], ph[gi + sy], ph[gi - sy], ph[gi + s], ph[gi - s]};
        int ok = 1;
        for (int q = 0; q < 6; q++) ok &= a6[q] < 252;
        if (!ok) continue;
        float g[3] = {(float)cnt_pdiff(a6[0], a6[1]), (float)cnt_pdiff(a6[2], a6[3]), (float)cnt_pdiff(a6[4], a6[5])};
        if (mask) {
            const size_t st[3] = {HW, (size_t)W, 1};
            for (int ax = 0; ax < 3 && ok; ax++) {
                int acc = 0, prev = ph[gi - s * st[ax]];
                if (prev >= 252) { ok = 0; break; }
                for (int k = -s + 1; k <= s; k++) {
                    const int v = ph[gi + k * (long)st[ax]];
                    if (v >= 252) { ok = 0; break; }
                    acc += cnt_pdiff(v, prev), prev = v;
                }
                g[ax] = (float)acc;
            }
            if (!ok) continue;
        }
        const float gn = sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        if (gn < 1e-3f) continue;
        const float gturn = gn * (1.f / 252.f) / (2.f * s);
        for (int di = 0; di < nd; di++) {
            const float d = dist[di];
            const int zz = (int)lrintf(z + d * g[0] / gn), yy = (int)lrintf(y + d * g[1] / gn), xx = (int)lrintf(x + d * g[2] / gn);
            if (zz < 0 || zz >= D || yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
            const size_t gj = (size_t)zz * HW + (size_t)yy * W + xx;
            const int p1 = ph[gj];
            if (p1 >= 252 || gj == li) continue;
            if (mask) {
                const float ex = gturn * d;
                if (ex > 0.4f || fabsf(cnt_pdiff(p1, p0) * (1.f / 252.f) - ex) > 0.15f) continue;
            }
            if (np < cap) pi[np] = (int32_t)li, pj[np] = (int32_t)gj, dW[np] = cnt_pdiff(p1, p0) * (1.f / 252.f), pw[np] = w;
            np++;
        }
    }
    return np;
}

/* the per-voxel weight of vt_losses: pw where comp != 0, else 0 (wgt) */
static nt comp_w(nt c, nt pw)
{
    nt on = b2f(nt_gt(c, nt_const(0)));
    return pw ? nt_mul(on, real(pw)) : on;
}

nt nt_phase_shift_loss(nt ph, nt tg, nt comp, nt pw, double delta, int64_t ncomp)
{
    nt p = flat(ph), c = flat(real(comp)), w = flat(comp_w(comp, pw));
    nt on = nt_gt(w, nt_const(0));
    nt t = nt_where(on, flat(real(tg)), nt_const(0));   /* tg is NaN off the labels */
    nt ci = nt_cast(c, NT_I32);
    nt W = nt_scatter_add(ci, w, ncomp), Sp = nt_scatter_add(ci, nt_mul(w, p), ncomp), St = nt_scatter_add(ci, nt_mul(w, t), ncomp);
    nt mp = nt_gather(sdiv(Sp, W), ci), mt = nt_gather(sdiv(St, W), ci);
    nt r = nt_sub(nt_sub(p, mp), nt_sub(t, mt));
    return sdiv(nt_sum_all(nt_mul(w, huber(r, delta))), nt_sum_all(w));
}

nt nt_phase_density_loss(nt inc, nt tg, nt comp, nt pw, double delta)
{
    const int r = nt_rank(inc);
    const int64_t L = nt_dim(inc, -1);
    int64_t lo0[NT_MAXDIM] = {0}, hi0[NT_MAXDIM], lo1[NT_MAXDIM] = {0}, hi1[NT_MAXDIM];
    for (int i = 0; i < r; i++) hi0[i] = hi1[i] = inc->shape[i];
    hi0[r - 1] = L - 1, lo1[r - 1] = 1;
    nt c = real(comp), w = comp_w(comp, pw);
    nt c0 = nt_slice(c, lo0, hi0), c1 = nt_slice(c, lo1, hi1);
    nt same = nt_mul(b2f(nt_eq(c0, c1)), b2f(nt_gt(c1, nt_const(0))));
    nt wd = nt_mul(same, nt_min(nt_slice(w, lo0, hi0), nt_slice(w, lo1, hi1)));
    nt on = nt_gt(wd, nt_const(0));
    nt t = real(tg);
    nt dt = nt_where(on, nt_sub(nt_slice(t, lo1, hi1), nt_slice(t, lo0, hi0)), nt_const(0));
    nt res = nt_sub(nt_slice(inc, lo1, hi1), dt);
    return sdiv(nt_sum_all(nt_mul(wd, huber(res, delta))), nt_sum_all(wd));
}

nt nt_shift_huber(nt r, double delta)
{
    nt x = flat(r);
    return nt_mean_all(huber(nt_sub(x, nt_mean_all(x)), delta));
}
