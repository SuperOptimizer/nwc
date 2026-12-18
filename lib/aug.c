/* 3D augmentation written as nt_* ops, so it runs on every backend and fuses into the step. */
#include <math.h>
#include <string.h>
#include "../src/nwc.h"

static nt ic(int64_t v) { return nt_full(NT_I32, 0, nullptr, (double)v); }

/* uniform [0, 1) per sample, shaped [N][1][1][1][1] */
static nt per_sample(int64_t n, uint64_t seed, int tag) { return nt_rand(5, (int64_t[]){n, 1, 1, 1, 1}, nwc_hash(seed, (uint64_t)tag)); }
static nt sym(int64_t n, uint64_t seed, int tag) { return nt_adds(nt_muls(per_sample(n, seed, tag), 2), -1); }   /* [-1, 1) */

/* index grid along spatial axis a (0..2) of [1][1][D][H][W], real */
static nt grid(int a, int64_t len)
{
    int64_t sh[5] = {1, 1, 1, 1, 1};
    sh[2 + a] = len;
    return nt_reshape(nt_cast(nt_arange(len), NT_F32), 5, sh);
}

/* separable box blur of a [N][3][D][H][W] field, one channel at a time */
static nt depthwise_box(nt f, int k)
{
    nwc_act_hold++;   /* (a displacement field: NWC_ACT=fp8 rounding it moved the warp by a voxel) */
    for (int a = 0; a < 3; a++) {
        int64_t ws[5] = {3, 1, 1, 1, 1};
        ws[2 + a] = k;
        int pad[3] = {0, 0, 0};
        pad[a] = k / 2;
        f = nt_conv(f, nt_full(NT_F32, 5, ws, 1.0 / k), nullptr, pad, nullptr, 3);
    }
    nwc_act_hold--;
    return f;
}

nt nt_aug(nt x, nt labels, uint64_t seed, const nt_aug_cfg *cfg, nt *labels_out)
{
    if (nt_rank(x) != 5) nwc_fail("nt_aug: x must be [N][C][D][H][W]");
    const int64_t N = nt_dim(x, 0), C = nt_dim(x, 1), S[3] = {nt_dim(x, 2), nt_dim(x, 3), nt_dim(x, 4)};
    if (labels) {
        if (nt_rank(labels) != 4 || nt_dim(labels, 0) != N || nt_dim(labels, 1) != S[0] || nt_dim(labels, 2) != S[1] || nt_dim(labels, 3) != S[2])
            nwc_fail("nt_aug: labels must be [N][D][H][W]");
        if (nt_type(labels) == NT_F32) nwc_fail("nt_aug: labels must be integer");
    }
    nt_aug_cfg zero = {0};
    if (!cfg) cfg = &zero;
    const int64_t DHW = S[0] * S[1] * S[2];

    if (cfg->flip_p > 0 || cfg->permute || cfg->rot > 0 || cfg->scale > 0 || cfg->elastic_alpha > 0) {
        nt p[3];   /* centred output coordinates, broadcastable to [N][1][D][H][W] */
        for (int a = 0; a < 3; a++) p[a] = nt_adds(grid(a, S[a]), -0.5 * (double)(S[a] - 1));
        for (int a = 0; a < 3 && cfg->flip_p > 0; a++) {
            nt bit = nt_cast(nt_lt(per_sample(N, seed, 10 + a), nt_const(cfg->flip_p)), NT_F32);
            p[a] = nt_mul(p[a], nt_adds(nt_muls(bit, -2), 1));
        }
        if (cfg->permute) {
            if (S[0] != S[1] || S[1] != S[2]) nwc_fail("nt_aug: permute needs a cubic volume");
            static const int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
            nt k = nt_min(nt_floor(nt_muls(per_sample(N, seed, 20), 6)), nt_const(5));
            nt q[3];
            for (int a = 0; a < 3; a++) {
                q[a] = nullptr;
                for (int m = 0; m < 6; m++) {
                    nt t = nt_mul(nt_cast(nt_eq(k, nt_const(m)), NT_F32), p[perms[m][a]]);
                    q[a] = q[a] ? nt_add(q[a], t) : t;
                }
            }
            memcpy(p, q, sizeof p);
        }
        if (cfg->rot > 0 || cfg->scale > 0) {
            nt ax = nt_muls(sym(N, seed, 30), cfg->rot), ay = nt_muls(sym(N, seed, 31), cfg->rot), az = nt_muls(sym(N, seed, 32), cfg->rot);
            nt sx = nt_sin(ax), cx = nt_cos(ax), sy = nt_sin(ay), cy = nt_cos(ay), sz = nt_sin(az), cz = nt_cos(az);
            /* rotate about axis 0, then 1, then 2; sampling coordinates divide by the zoom */
            nt inv = nt_recip(nt_adds(nt_muls(sym(N, seed, 33), cfg->scale), 1));
            nt a0 = p[0], a1 = nt_sub(nt_mul(cx, p[1]), nt_mul(sx, p[2])), a2 = nt_add(nt_mul(sx, p[1]), nt_mul(cx, p[2]));
            nt b0 = nt_add(nt_mul(cy, a0), nt_mul(sy, a2)), b1 = a1, b2 = nt_sub(nt_mul(cy, a2), nt_mul(sy, a0));
            nt c0 = nt_sub(nt_mul(cz, b0), nt_mul(sz, b1)), c1 = nt_add(nt_mul(sz, b0), nt_mul(cz, b1));
            p[0] = nt_mul(c0, inv), p[1] = nt_mul(c1, inv), p[2] = nt_mul(b2, inv);
        }
        if (cfg->elastic_alpha > 0) {
            const int k = cfg->elastic_k > 0 ? cfg->elastic_k : 7;
            nt f = nt_adds(nt_rand(5, (int64_t[]){N, 3, S[0], S[1], S[2]}, nwc_hash(seed, 40)), -0.5);
            f = depthwise_box(depthwise_box(f, k), k);
            nt rms = nt_sqrt(nt_adds(nt_mean(nt_square(f), 0x1e, 1), 1e-12));   /* per sample */
            f = nt_muls(nt_div(f, rms), cfg->elastic_alpha);
            for (int a = 0; a < 3; a++) {
                int64_t lo[5] = {0, a, 0, 0, 0}, hi[5] = {N, a + 1, S[0], S[1], S[2]};
                p[a] = nt_add(p[a], nt_slice(f, lo, hi));
            }
        }
        /* source coordinates (clamped to the volume) as corner indices and weights, all [N][1][D][H][W] */
        nt fr[3], i0[3], i1[3], n0[3];
        nt full = nt_full(NT_F32, 5, (int64_t[]){N, 1, S[0], S[1], S[2]}, 0);
        for (int a = 0; a < 3; a++) {
            nt s = nt_add(nt_clamp(nt_adds(p[a], 0.5 * (double)(S[a] - 1)), 0, (double)(S[a] - 1)), full);
            nt f0 = nt_floor(s);
            fr[a] = nt_sub(s, f0);
            i0[a] = nt_cast(f0, NT_I32);
            i1[a] = nt_cast(nt_min(nt_adds(f0, 1), nt_const((double)(S[a] - 1))), NT_I32);
            n0[a] = nt_cast(nt_floor(nt_adds(s, 0.5)), NT_I32);
        }
        const int64_t st[3] = {S[1] * S[2], S[2], 1};
        nt base = nt_add(nt_mul(nt_reshape(nt_arange(N), 5, (int64_t[]){N, 1, 1, 1, 1}), ic(C * DHW)),
                         nt_mul(nt_reshape(nt_arange(C), 5, (int64_t[]){1, C, 1, 1, 1}), ic(DHW)));
        nt out = nullptr;
        for (int c = 0; c < 8; c++) {
            nt idx = base, w = nullptr;
            for (int a = 0; a < 3; a++) {
                const int hi = c >> a & 1;
                idx = nt_add(idx, nt_mul(hi ? i1[a] : i0[a], ic(st[a])));
                nt wa = hi ? fr[a] : nt_adds(nt_neg(fr[a]), 1);
                w = w ? nt_mul(w, wa) : wa;
            }
            nt t = nt_mul(w, nt_gather(x, idx));
            out = out ? nt_add(out, t) : t;
        }
        x = out;
        if (labels) {
            nt idx = nt_mul(nt_reshape(nt_arange(N), 5, (int64_t[]){N, 1, 1, 1, 1}), ic(DHW));
            for (int a = 0; a < 3; a++) idx = nt_add(idx, nt_mul(n0[a], ic(st[a])));
            labels = nt_gather(labels, nt_reshape(idx, 4, (int64_t[]){N, S[0], S[1], S[2]}));
        }
    }
    if (cfg->gamma > 0) {
        const unsigned all = 0x1e;
        nt mn = nt_neg(nt_amax(nt_neg(x), all, 1)), mx = nt_amax(x, all, 1);
        nt rg = nt_adds(nt_sub(mx, mn), 1e-6);
        nt y = nt_clamp(nt_div(nt_sub(x, mn), rg), 1e-6, 1);
        nt gam = nt_exp(nt_muls(sym(N, seed, 50), cfg->gamma));
        x = nt_add(nt_mul(nt_exp(nt_mul(gam, nt_log(y))), rg), mn);
    }
    if (cfg->int_scale > 0) x = nt_mul(x, nt_adds(nt_muls(sym(N, seed, 51), cfg->int_scale), 1));
    if (cfg->int_shift > 0) x = nt_add(x, nt_muls(sym(N, seed, 52), cfg->int_shift));
    if (cfg->noise_std > 0) {
        nt u1 = nt_clamp(nt_adds(nt_muls(nt_rand(5, (int64_t[]){N, C, S[0], S[1], S[2]}, nwc_hash(seed, 60)), -1), 1), 1e-7, 1);   /* (1 - u in (0, 1]: u + 1e-7 rounded above 1 near 1, log > 0, sqrt NaN) */
        nt u2 = nt_rand(5, (int64_t[]){N, C, S[0], S[1], S[2]}, nwc_hash(seed, 61));
        nt g = nt_mul(nt_sqrt(nt_muls(nt_log(u1), -2)), nt_cos(nt_muls(u2, 2 * M_PI)));
        x = nt_add(x, nt_muls(g, cfg->noise_std));
    }
    if (labels_out) *labels_out = labels;
    return x;
}

/* the points of x's samples (pts [N][P][3], voxel coordinates d h w) where nt_aug(x, ..., seed, cfg) puts them: the inverse of
   its sampling map (flips, permutation, rotation, zoom; elastic is not invertible: refused), from the same per-sample draws */
nt nt_aug_points(nt pts, uint64_t seed, const nt_aug_cfg *cfg, const int64_t S[3])
{
    if (nt_rank(pts) != 3 || nt_dim(pts, 2) != 3) nwc_fail("nt_aug_points: pts must be [N][P][3]");
    if (cfg && cfg->elastic_alpha > 0) nwc_fail("nt_aug_points: an elastic map has no closed inverse");
    const int64_t N = nt_dim(pts, 0), Pn = nt_dim(pts, 1);
    nt s[3];
    for (int a = 0; a < 3; a++)
        s[a] = nt_adds(nt_reshape(nt_slice(nt_cast(pts, NT_F32), (int64_t[]){0, 0, a}, (int64_t[]){N, Pn, a + 1}), 2, (int64_t[]){N, Pn}), -0.5 * (double)(S[a] - 1));
    if (!cfg) return pts;
#define DRAW(tag) nt_reshape(per_sample(N, seed, tag), 2, (int64_t[]){N, 1})
#define SYM(tag) nt_adds(nt_muls(DRAW(tag), 2), -1)
    if (cfg->rot > 0 || cfg->scale > 0) {   /* p = Rz Ry Rx q / zoom: q = Rx^T Ry^T Rz^T (p zoom) */
        nt ax = nt_muls(SYM(30), cfg->rot), ay = nt_muls(SYM(31), cfg->rot), az = nt_muls(SYM(32), cfg->rot);
        nt sx = nt_sin(ax), cx = nt_cos(ax), sy = nt_sin(ay), cy = nt_cos(ay), sz = nt_sin(az), cz = nt_cos(az);
        nt inv = nt_recip(nt_adds(nt_muls(SYM(33), cfg->scale), 1));
        nt c0 = nt_div(s[0], inv), c1 = nt_div(s[1], inv), b2 = nt_div(s[2], inv);
        nt b0 = nt_add(nt_mul(cz, c0), nt_mul(sz, c1)), b1 = nt_sub(nt_mul(cz, c1), nt_mul(sz, c0));
        nt a0 = nt_sub(nt_mul(cy, b0), nt_mul(sy, b2)), a2 = nt_add(nt_mul(sy, b0), nt_mul(cy, b2)), a1 = b1;
        s[0] = a0, s[1] = nt_add(nt_mul(cx, a1), nt_mul(sx, a2)), s[2] = nt_sub(nt_mul(cx, a2), nt_mul(sx, a1));
    }
    if (cfg->permute) {   /* q[a] = p[perm[a]]: p[perm[a]] = q[a] */
        static const int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
        nt k = nt_min(nt_floor(nt_muls(DRAW(20), 6)), nt_const(5)), q[3] = {nullptr, nullptr, nullptr};
        for (int m = 0; m < 6; m++) {
            nt on = nt_cast(nt_eq(k, nt_const(m)), NT_F32);
            for (int a = 0; a < 3; a++) {
                nt t = nt_mul(on, s[a]);
                const int b = perms[m][a];
                q[b] = q[b] ? nt_add(q[b], t) : t;
            }
        }
        memcpy(s, q, sizeof s);
    }
    for (int a = 0; a < 3 && cfg->flip_p > 0; a++) {
        nt bit = nt_cast(nt_lt(DRAW(10 + a), nt_const(cfg->flip_p)), NT_F32);
        s[a] = nt_mul(s[a], nt_adds(nt_muls(bit, -2), 1));
    }
#undef DRAW
#undef SYM
    for (int a = 0; a < 3; a++) s[a] = nt_reshape(nt_adds(s[a], 0.5 * (double)(S[a] - 1)), 3, (int64_t[]){N, Pn, 1});
    return nt_concat(3, s, 2);
}
