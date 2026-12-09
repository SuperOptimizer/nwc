/* Attention variants of the Vesuvius nets, composed from nt_* primitives (so gradients and every backend come free).
   Sources: ~/ufsm/src/attn.h and nn_attn.cu (bottleneck block: QK-norm eps 1e-6, axial 3D RoPE, SwiGLU, pre-LN eps 1e-5),
   nn_attn_ray.cu (radial ray gather / scatter), nn_attn_dfm.cu (deformable sampling). Weights are [in][out] (nt_linear);
   the sources store [out][in]. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "../src/nwc.h"

static nt ic(int v) { return nt_full(NT_I32, 0, nullptr, v); }
static nt fc(double v) { return nt_const(v); }

static nt last_slice(nt x, int64_t lo, int64_t hi)
{
    int64_t a[NT_MAXDIM] = {0}, b[NT_MAXDIM];
    const int r = nt_rank(x);
    for (int i = 0; i < r; i++) b[i] = nt_dim(x, i);
    a[r - 1] = lo, b[r - 1] = hi;
    return nt_slice(x, a, b);
}

/* x [..., C] as heads of C / heads dims: each head scaled to unit RMS (eps 1e-6), times gain [C] (null: 1) */
nt nt_qk_norm(nt x, int heads, nt gain)
{
    const int r = nt_rank(x);
    int64_t sh[NT_MAXDIM];
    for (int i = 0; i < r; i++) sh[i] = nt_dim(x, i);
    const int64_t C = sh[r - 1];
    sh[r - 1] = heads, sh[r] = C / heads;
    nt v = nt_reshape(x, r + 1, sh);
    v = nt_mul(v, nt_rsqrt(nt_adds(nt_mean(nt_square(v), 1u << r, 1), 1e-6)));
    sh[r - 1] = C;
    v = nt_reshape(v, r, sh);
    return gain ? nt_mul(v, gain) : v;
}

/* x [..., S, heads, hd], pos [S][3] token coordinates; hd = 3 per, axis a rotates dims [a per, (a + 1) per) in per / 2 pairs
   (2i, 2i + 1) at angle pos base^(-i / (per / 2)): (u, v) -> (u c - v s, u s + v c). Zero positions rotate by nothing. */
/* the tables of the last few (positions, S, hd, base): a ViT rebuilds its step every step, each layer's q and k the same
   tables (kaggle_surf: 48 a step, 2.2M cos / sin / pow, ~50 ms of host time a step before the device starts) */
static struct { uint64_t h; int64_t S, hd; double base; float *t; } rope_memo[8];
static int rope_next;
static const float *rope_tables(const float *pos, int64_t S, int64_t hd, double base)
{
    uint64_t h = 1469598103934665603ull;
    for (int64_t i = 0; i < 3 * S; i++) {
        uint32_t u;
        memcpy(&u, &pos[i], 4);
        h = (h ^ u) * 0x100000001b3ull;
    }
    for (int m = 0; m < 8; m++)
        if (rope_memo[m].t && rope_memo[m].h == h && rope_memo[m].S == S && rope_memo[m].hd == hd && rope_memo[m].base == base) return rope_memo[m].t;
    const int64_t per = hd / 3, np = per / 2;
    float *cs = malloc(sizeof(float) * S * hd * 2), *sn = cs + S * hd;
    for (int64_t t = 0; t < S; t++)
        for (int a = 0; a < 3; a++)
            for (int i = 0; i < np; i++) {
                const double ang = pos[3 * t + a] * pow(base, -(double)i / np);
                const int64_t o = t * hd + a * per + 2 * i;
                cs[o] = cs[o + 1] = (float)cos(ang);
                sn[o] = -(float)sin(ang), sn[o + 1] = (float)sin(ang);
            }
    const int m = rope_next++ & 7;
    free(rope_memo[m].t);
    rope_memo[m].h = h, rope_memo[m].S = S, rope_memo[m].hd = hd, rope_memo[m].base = base, rope_memo[m].t = cs;
    return cs;
}
nt nt_rope3(nt x, const float *pos, double base)
{
    const int r = nt_rank(x);
    const int64_t S = nt_dim(x, r - 3), hd = nt_dim(x, -1);
    if (hd % 6) nwc_fail("nt_rope3: head dim %lld not a multiple of 6", (long long)hd);
    const float *cs = rope_tables(pos, S, hd, base), *sn = cs + S * hd;
    nt c = nt_input(NT_F32, 3, (int64_t[]){S, 1, hd}, cs), s = nt_input(NT_F32, 3, (int64_t[]){S, 1, hd}, sn);
    int64_t sh[NT_MAXDIM], fl[NT_MAXDIM];
    for (int i = 0; i < r; i++) sh[i] = fl[i] = nt_dim(x, i);
    sh[r - 1] = hd / 2, sh[r] = 2;
    nt sw = nt_reshape(nt_flip(nt_reshape(x, r + 1, sh), 1u << r), r, fl);
    return nt_add(nt_mul(x, c), nt_mul(sw, s));
}

/* token positions of a grid of D x H x W (z y x order) after nreg register tokens: pos [nreg + D H W][3] (registers at 0) */
void nt_grid_pos(float *pos, int nreg, int D, int H, int W)
{
    memset(pos, 0, sizeof(float) * 3 * nreg);
    float *p = pos + 3 * nreg;
    for (int z = 0; z < D; z++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++, p += 3) p[0] = z, p[1] = y, p[2] = x;
}

/* rotate-half RoPE (dinovol rope_apply): x [..., S, hd] -> x cos + [-x2 | x1] sin, sin / cos [.., S - prefix, hd] broadcast over
   x's leading axes; the first `prefix` tokens are left as they are */
nt nt_rope_apply(nt x, nt sin, nt cos, int prefix)
{
    const int r = nt_rank(x);
    const int64_t S = nt_dim(x, r - 2), hd = nt_dim(x, -1);
    int64_t a[NT_MAXDIM] = {0}, b[NT_MAXDIM];
    for (int i = 0; i < r; i++) b[i] = nt_dim(x, i);
    nt head = nullptr;
    if (prefix) {
        b[r - 2] = prefix, head = nt_slice(x, a, b);
        a[r - 2] = prefix, b[r - 2] = S, x = nt_slice(x, a, b);
    }
    nt x1 = last_slice(x, 0, hd / 2), x2 = last_slice(x, hd / 2, hd);
    nt rot = nt_concat(2, (nt[]){nt_neg(x2), x1}, r - 1);
    nt y = nt_add(nt_mul(x, cos), nt_mul(rot, sin));
    return prefix ? nt_concat(2, (nt[]){head, y}, r - 2) : y;
}

/* Compass RoPE (dinovol_2 model/rope.py CompassRopePositionEmbedding, 3D, use_dft): per head h and pair p a frequency vector
   radii[h][p] (sin pol cos az, sin pol sin az, cos pol) (angles[h][p] = (az, pol)), mixed over the pairs by the orthonormal
   Hartley matrix (cos + sin)(2 pi i j / P) / sqrt P; phases 2 pi coords . f, tiled twice to hd. x [B][heads][prefix + T][hd],
   coords [T][3] (host). radii / angles are parameters: the gradient reaches them. */
nt nt_rope_compass(nt x, nt radii, nt angles, const float *coords, int64_t T, int prefix)
{
    const int64_t H = nt_dim(radii, 0), P = nt_dim(radii, 1);
    float *m = malloc(sizeof(float) * (size_t)(P * P));
    for (int64_t i = 0; i < P; i++)
        for (int64_t j = 0; j < P; j++) {
            const double ph = 2 * M_PI / (double)P * (double)i * (double)j;
            m[i * P + j] = (float)((cos(ph) + sin(ph)) / sqrt((double)P));
        }
    nt M = nt_input(NT_F32, 2, (int64_t[]){P, P}, m);
    free(m);
    nt az = nt_reshape(nt_slice(angles, (int64_t[]){0, 0, 0}, (int64_t[]){H, P, 1}), 2, (int64_t[]){H, P});
    nt pol = nt_reshape(nt_slice(angles, (int64_t[]){0, 0, 1}, (int64_t[]){H, P, 2}), 2, (int64_t[]){H, P});
    nt sp = nt_sin(pol);
    nt dir = nt_concat(3, (nt[]){nt_reshape(nt_mul(sp, nt_cos(az)), 3, (int64_t[]){H, P, 1}),
                                 nt_reshape(nt_mul(sp, nt_sin(az)), 3, (int64_t[]){H, P, 1}),
                                 nt_reshape(nt_cos(pol), 3, (int64_t[]){H, P, 1})}, 2);
    nt f = nt_matmul(M, nt_mul(nt_reshape(radii, 3, (int64_t[]){H, P, 1}), dir));   /* [H][P][3] */
    nt c = nt_input(NT_F32, 2, (int64_t[]){T, 3}, coords);
    nt ph = nt_muls(nt_matmul(c, nt_transpose(f, 1, 2)), 2 * M_PI);   /* [H][T][P] */
    ph = nt_concat(2, (nt[]){ph, ph}, 2);
    return nt_rope_apply(x, nt_sin(ph), nt_cos(ph), prefix);
}

/* dinovol's token coordinates of a D x H x W patch grid, normalize_coords "separate", no augmentation: 2 (i + 0.5) / n - 1 */
void nt_rope_grid_coords(float *c, int64_t D, int64_t H, int64_t W)
{
    for (int64_t z = 0; z < D; z++)
        for (int64_t y = 0; y < H; y++)
            for (int64_t x = 0; x < W; x++, c += 3)
                c[0] = (float)(2 * (z + 0.5) / D - 1), c[1] = (float)(2 * (y + 0.5) / H - 1), c[2] = (float)(2 * (x + 0.5) / W - 1);
}

nt nt_swiglu(nt h)   /* [..., 2F] = [a | b] -> silu(a) b */
{
    const int64_t F = nt_dim(h, -1) / 2;
    return nt_mul(nt_silu(last_slice(h, 0, F)), last_slice(h, F, 2 * F));
}

/* heads of x [B, S, C] -> [B, heads, S, hd] and back */
static nt to_heads(nt x, int heads)
{
    const int64_t B = nt_dim(x, 0), S = nt_dim(x, 1), C = nt_dim(x, 2);
    return nt_permute(nt_reshape(x, 4, (int64_t[]){B, S, heads, C / heads}), (int[]){0, 2, 1, 3});
}
static nt from_heads(nt x)
{
    const int64_t B = nt_dim(x, 0), H = nt_dim(x, 1), S = nt_dim(x, 2), d = nt_dim(x, 3);
    return nt_reshape(nt_permute(x, (int[]){0, 2, 1, 3}), 3, (int64_t[]){B, S, H * d});
}

/* The hybrid U-Net bottleneck block (nn_attn.cu at_block_fwd): x [B, S, C] (S = nreg + D H W tokens); pre-LN self-attention
   with QK-norm and optional axial RoPE (p->pos [S][3], null: none), then a pre-LN SwiGLU MLP; both residual. */
nt nt_attn_block(nt x, const nt_attn_block_p *p)
{
    const int C = (int)nt_dim(x, 2), hd = C / p->heads;
    nt xn = nt_layer_norm(x, p->ln1g, p->ln1b, 1e-5);
    nt qkv = nt_linear(xn, p->wqkv, p->bqkv);
    nt q = nt_qk_norm(last_slice(qkv, 0, C), p->heads, p->qg), k = nt_qk_norm(last_slice(qkv, C, 2 * C), p->heads, p->kg);
    nt v = last_slice(qkv, 2 * C, 3 * C);
    const int64_t B = nt_dim(x, 0), S = nt_dim(x, 1);
    if (p->pos) {
        q = nt_rope3(nt_reshape(q, 4, (int64_t[]){B, S, p->heads, hd}), p->pos, p->base);
        k = nt_rope3(nt_reshape(k, 4, (int64_t[]){B, S, p->heads, hd}), p->pos, p->base);
        q = nt_reshape(q, 3, (int64_t[]){B, S, C}), k = nt_reshape(k, 3, (int64_t[]){B, S, C});
    }
    nt o = from_heads(nt_attention(to_heads(q, p->heads), to_heads(k, p->heads), to_heads(v, p->heads), nullptr));
    nt x1 = nt_add(x, nt_linear(o, p->wo, p->bo));
    nt h = nt_linear(nt_layer_norm(x1, p->ln2g, p->ln2b, 1e-5), p->w1, p->b1);
    return nt_add(x1, nt_linear(nt_swiglu(h), p->w2, p->b2));
}

/* Windowed attention: q, k, v [B, D, H, W, hd] (heads folded into B), non-overlapping windows wd x wh x ww (each divides its axis),
   attention within each window; output [B, D, H, W, hd]. */
nt nt_window_attention(nt q, nt k, nt v, const int *win, nt mask)
{
    const int64_t B = nt_dim(q, 0), d[3] = {nt_dim(q, 1), nt_dim(q, 2), nt_dim(q, 3)}, hd = nt_dim(q, 4);
    for (int a = 0; a < 3; a++)
        if (d[a] % win[a]) nwc_fail("nt_window_attention: window %d does not divide %lld", win[a], (long long)d[a]);
    const int64_t n[3] = {d[0] / win[0], d[1] / win[1], d[2] / win[2]}, L = (int64_t)win[0] * win[1] * win[2], NW = n[0] * n[1] * n[2];
    nt in[3] = {q, k, v}, w[3];
    for (int i = 0; i < 3; i++) {
        nt t = nt_reshape(in[i], 8, (int64_t[]){B, n[0], win[0], n[1], win[1], n[2], win[2], hd});
        t = nt_permute(t, (int[]){0, 1, 3, 5, 2, 4, 6, 7});
        w[i] = nt_reshape(t, 4, (int64_t[]){B, NW, L, hd});
    }
    nt o = nt_attention(w[0], w[1], w[2], mask);
    o = nt_reshape(o, 8, (int64_t[]){B, n[0], n[1], n[2], win[0], win[1], win[2], hd});
    o = nt_permute(o, (int[]){0, 1, 4, 2, 5, 3, 6, 7});
    return nt_reshape(o, 5, (int64_t[]){B, d[0], d[1], d[2], hd});
}

/* ---- radial ray attention (nn_attn_ray.cu) ---- */
struct nt_rays {
    int n, Q, Nr, S;
    int32_t *row;     /* [n Q Nr 4] grid row (b S + token) of each stencil corner */
    float *w, *wn;    /* [n Q Nr 4] stencil weight (0 for slots past the ray's length); w / (summed weights at the row) */
    float *mask;      /* [n Q 1 1 Nr] additive key mask */
};

/* one ray record = AT_RAY_F floats: u0, v0, du, dv, r0, arc, len, k (the plane index along the axis); ray [n][Q][8], ad [n] */
nt_rays *nt_rays_make(int n, int D, int Hh, int W, const int *ad, int Q, int Nr, const float *ray)
{
    nt_rays *R = calloc(1, sizeof *R);
    const int64_t S = (int64_t)D * Hh * W, ns = (int64_t)n * Q * Nr;
    R->n = n, R->Q = Q, R->Nr = Nr, R->S = (int)S;
    R->row = calloc(ns * 4, sizeof(int32_t));
    R->w = calloc(ns * 4, sizeof(float));
    R->wn = calloc(ns * 4, sizeof(float));
    R->mask = calloc(ns, sizeof(float));
    float *acc = calloc((size_t)n * S, sizeof(float));
    for (int64_t s = 0; s < ns; s++) {
        const int64_t rq = s / Nr, b = rq / Q;
        const int i = (int)(s % Nr), a = ad[b];
        const float *rr = ray + rq * 8;
        const int Nu = a == 0 ? Hh : D, Nv = a == 2 ? Hh : W, len = (int)rr[6] > 0 ? (int)rr[6] : 1;
        R->mask[s] = i >= len ? -1e9f : 0;
        if (i >= (int)rr[6]) continue;   /* at_ray_corners_h */
        float pu = rr[0] + i * rr[2], pv = rr[1] + i * rr[3];
        pu = pu < 0 ? 0 : pu > Nu - 1 ? Nu - 1 : pu, pv = pv < 0 ? 0 : pv > Nv - 1 ? Nv - 1 : pv;
        int a0 = (int)pu, b0 = (int)pv;
        a0 = a0 > Nu - 2 ? Nu - 2 : a0, b0 = b0 > Nv - 2 ? Nv - 2 : b0;
        a0 = a0 < 0 ? 0 : a0, b0 = b0 < 0 ? 0 : b0;
        const float fu = pu - a0, fv = pv - b0;
        const int a1 = a0 + 1 < Nu ? a0 + 1 : a0, b1 = b0 + 1 < Nv ? b0 + 1 : b0;
        const int ia[4] = {a0, a1, a0, a1}, ib[4] = {b0, b0, b1, b1};
        const float cw[4] = {(1 - fu) * (1 - fv), fu * (1 - fv), (1 - fu) * fv, fu * fv};
        const int k = (int)rr[7];
        for (int c = 0; c < 4; c++) {   /* at_ray_tok */
            const int z = a == 0 ? k : ia[c], y = a == 0 ? ia[c] : a == 1 ? k : ib[c], x = a == 2 ? k : ib[c];
            R->row[s * 4 + c] = (int32_t)(b * S + ((int64_t)z * Hh + y) * W + x);
            R->w[s * 4 + c] = cw[c];
            if (cw[c] != 0) acc[R->row[s * 4 + c]] += cw[c];
        }
    }
    for (int64_t s = 0; s < ns * 4; s++) {
        const float a = acc[R->row[s]];
        R->wn[s] = a > 1e-6f ? R->w[s] / a : 0;
    }
    free(acc);
    return R;
}
void nt_rays_free(nt_rays *R)
{
    if (!R) return;
    free(R->row), free(R->w), free(R->wn), free(R->mask), free(R);
}

/* x [n, S, C] -> ray samples [n, Q, Nr, C]: the stencil-weighted sum of the 4 corner rows (norm: weights divided by the row's total) */
nt nt_rays_gather(nt x, const nt_rays *R, int norm)
{
    const int64_t C = nt_dim(x, 2), ns = (int64_t)R->n * R->Q * R->Nr;
    int32_t *ix = malloc(sizeof(int32_t) * ns * 4 * C);
    for (int64_t s = 0; s < ns * 4; s++)
        for (int64_t c = 0; c < C; c++) ix[s * C + c] = (int32_t)(R->row[s] * C + c);
    nt idx = nt_input(NT_I32, 5, (int64_t[]){R->n, R->Q, R->Nr, 4, C}, ix);
    nt w = nt_input(NT_F32, 5, (int64_t[]){R->n, R->Q, R->Nr, 4, 1}, norm ? R->wn : R->w);
    free(ix);
    nt g = nt_gather(nt_reshape(x, 1, (int64_t[]){-1}), idx);
    return nt_sum(nt_mul(g, w), 1u << 3, 0);
}

/* the adjoint, normalised: o[v] = sum_s w(s, v) y_s / sum_s w(s, v); y [n, Q, Nr, C] -> [n, S, C] */
nt nt_rays_scatter(nt y, const nt_rays *R)
{
    const int64_t C = nt_dim(y, 3), ns = (int64_t)R->n * R->Q * R->Nr;
    int32_t *ix = malloc(sizeof(int32_t) * ns * 4 * C);
    for (int64_t s = 0; s < ns * 4; s++)
        for (int64_t c = 0; c < C; c++) ix[s * C + c] = (int32_t)(R->row[s] * C + c);
    nt idx = nt_input(NT_I32, 1, (int64_t[]){ns * 4 * C}, ix);
    free(ix);
    nt w = nt_input(NT_F32, 5, (int64_t[]){R->n, R->Q, R->Nr, 4, 1}, R->wn);
    nt val = nt_mul(nt_reshape(y, 5, (int64_t[]){R->n, R->Q, R->Nr, 1, C}), w);
    nt o = nt_scatter_add(idx, nt_reshape(val, 1, (int64_t[]){-1}), (int64_t)R->n * R->S * C);
    return nt_reshape(o, 3, (int64_t[]){R->n, R->S, C});
}

/* Attention along rays: q, k, v [n, S, C] -> gather onto the samples, optional QK-norm (gains qg, kg [C], null: none) and RoPE
   (pos [n Q Nr][3], null: none), attention per ray (slots past a ray's length masked), normalised scatter back: [n, S, C]. */
nt nt_ray_attention(nt q, nt k, nt v, int heads, const nt_rays *R, nt qg, nt kg, const float *pos, double base)
{
    const int64_t C = nt_dim(q, 2), nq = (int64_t)R->n * R->Q, hd = C / heads;
    nt s[3] = {nt_rays_gather(q, R, 0), nt_rays_gather(k, R, 0), nt_rays_gather(v, R, 0)};
    for (int i = 0; i < 3; i++) s[i] = nt_reshape(s[i], 4, (int64_t[]){nq, R->Nr, heads, hd});
    if (qg || kg) {
        s[0] = nt_reshape(nt_qk_norm(nt_reshape(s[0], 3, (int64_t[]){nq, R->Nr, C}), heads, qg), 4, (int64_t[]){nq, R->Nr, heads, hd});
        s[1] = nt_reshape(nt_qk_norm(nt_reshape(s[1], 3, (int64_t[]){nq, R->Nr, C}), heads, kg), 4, (int64_t[]){nq, R->Nr, heads, hd});
    }
    if (pos) {   /* nt_rope3 takes one position table over S: apply per ray by treating (ray, slot) as one long sequence */
        for (int i = 0; i < 2; i++) {
            nt t = nt_reshape(s[i], 4, (int64_t[]){1, nq * R->Nr, heads, hd});
            s[i] = nt_reshape(nt_rope3(t, pos, base), 4, (int64_t[]){nq, R->Nr, heads, hd});
        }
    }
    nt m = nt_input(NT_F32, 4, (int64_t[]){nq, 1, 1, R->Nr}, R->mask);
    nt o = nt_attention(nt_permute(s[0], (int[]){0, 2, 1, 3}), nt_permute(s[1], (int[]){0, 2, 1, 3}),
                        nt_permute(s[2], (int[]){0, 2, 1, 3}), m);   /* [nq, heads, Nr, hd] */
    o = nt_reshape(nt_permute(o, (int[]){0, 2, 1, 3}), 4, (int64_t[]){R->n, R->Q, R->Nr, C});
    return nt_rays_scatter(o, R);
}

/* ---- multi-scale deformable attention (nn_attn_dfm.cu) ----
   v[l] [B, S_l, heads, hd] with level l a grid of dims[l] = {Dl, Hl, Wl} (z y x), f[l] level voxels per token-grid voxel;
   tokens: the D x H x W grid (z y x). off [B, T, heads, L, K, 3] (level-l voxels, z y x), logits [B, T, heads, L K].
   out[t, h] = sum_{l, k} softmax(logits)[l, k] trilinear(v_l, (t + 0.5) f_l - 0.5 + off), zero outside the level. -> [B, T, heads hd]
   Gradients flow to v, off and logits (the floor is piecewise constant). Integer index math in I32. */
nt nt_deform_attention(int L, const nt *v, const int64_t (*dims)[3], const double *f, const int64_t *grid, nt off, nt logits)
{
    const int64_t B = nt_dim(off, 0), T = nt_dim(off, 1), Hn = nt_dim(off, 2), K = nt_dim(off, 4), hd = nt_dim(v[0], 3);
    const int64_t sh5[5] = {B, T, Hn, K, hd};
    nt aw = nt_reshape(nt_softmax(logits, -1), 5, (int64_t[]){B, T, Hn, L, K});
    nt out = nullptr;
    nt ib = nt_mul(nt_reshape(nt_arange(B), 5, (int64_t[]){B, 1, 1, 1, 1}), ic(1));
    nt ih = nt_reshape(nt_arange(Hn), 5, (int64_t[]){1, 1, Hn, 1, 1});
    nt id = nt_reshape(nt_arange(hd), 5, (int64_t[]){1, 1, 1, 1, hd});
    for (int l = 0; l < L; l++) {
        const int64_t Dl = dims[l][0], Hl = dims[l][1], Wl = dims[l][2], Sl = Dl * Hl * Wl;
        float *c = malloc(sizeof(float) * T * 3);
        for (int64_t t = 0; t < T; t++) {
            const int64_t z = t / (grid[1] * grid[2]), y = (t / grid[2]) % grid[1], x = t % grid[2];
            c[3 * t] = (float)((z + 0.5) * f[l] - 0.5), c[3 * t + 1] = (float)((y + 0.5) * f[l] - 0.5), c[3 * t + 2] = (float)((x + 0.5) * f[l] - 0.5);
        }
        nt cen = nt_input(NT_F32, 5, (int64_t[]){1, T, 1, 1, 3}, c);
        free(c);
        nt o5 = nt_reshape(off, 5, (int64_t[]){B, T, Hn, L * K, 3});
        int64_t a[5] = {0, 0, 0, l * K, 0}, b[5] = {B, T, Hn, (l + 1) * K, 3};
        nt p = nt_add(nt_slice(o5, a, b), cen);   /* [B, T, Hn, K, 3] */
        nt fl = nt_floor(p), fr = nt_sub(p, fl), i0 = nt_cast(fl, NT_I32);
        const int64_t lim[3] = {Dl, Hl, Wl};
        nt co[3][2], cw[3][2], ok = nullptr;   /* per axis and corner: clamped index [.., K, 1], weight, validity */
        for (int ax = 0; ax < 3; ax++) {
            int64_t s0[5] = {0, 0, 0, 0, ax}, s1[5] = {B, T, Hn, K, ax + 1};
            nt i0a = nt_slice(i0, s0, s1), fa = nt_slice(fr, s0, s1);
            for (int q = 0; q < 2; q++) {
                nt ia = q ? nt_add(i0a, ic(1)) : i0a;
                nt in = nt_cast(nt_mul(nt_cast(nt_ge(ia, ic(0)), NT_I32), nt_cast(nt_lt(ia, ic((int)lim[ax])), NT_I32)), NT_F32);
                co[ax][q] = nt_min(nt_max(ia, ic(0)), ic((int)lim[ax] - 1));
                cw[ax][q] = nt_mul(q ? fa : nt_sub(fc(1), fa), in);
            }
        }
        (void)ok;
        nt lv = nt_reshape(v[l], 1, (int64_t[]){-1});
        int64_t a2[5] = {0, 0, 0, l, 0}, b2[5] = {B, T, Hn, l + 1, K};
        nt awl = nt_reshape(nt_slice(aw, a2, b2), 5, (int64_t[]){B, T, Hn, K, 1});
        nt base = nt_add(nt_mul(ib, ic((int)(Sl * Hn * hd))), nt_add(nt_mul(ih, ic((int)hd)), id));
        for (int q = 0; q < 8; q++) {
            const int qz = q >> 2, qy = (q >> 1) & 1, qx = q & 1;
            nt tok = nt_add(nt_mul(nt_add(nt_mul(co[0][qz], ic((int)Hl)), co[1][qy]), ic((int)Wl)), co[2][qx]);
            nt idx = nt_add(nt_mul(tok, ic((int)(Hn * hd))), base);   /* [B, T, Hn, K, hd] */
            nt w = nt_mul(awl, nt_mul(cw[0][qz], nt_mul(cw[1][qy], cw[2][qx])));
            nt term = nt_sum(nt_mul(nt_gather(lv, idx), w), 1u << 3, 0);   /* [B, T, Hn, hd] */
            out = out ? nt_add(out, term) : term;
        }
    }
    (void)sh5;
    return nt_reshape(out, 3, (int64_t[]){B, T, Hn * hd});
}
