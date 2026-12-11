/* Spatial sparsity: block-masked convs (nt_sparse_begin) against the reference, forward and gradients, the direct conv's
   skipped tiles included (bf16 and f32, a stride-2 conv, a pooled mask, group norm after); whole-volume inference that skips
   tiles by a coarse mask (host or zarr) or by the input's threshold, equal to the dense run; block-sparse tiles equal to the
   same run on the reference. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include "jit.h"
#include "nt_data.h"
#include "../third_party/ultra/mx.h"

static int env_backend(void)
{
    nwc_set_backend(nwc_backend_default());
    return nwc_backend();
}
static double reldiff(const float *a, const float *b, int64_t n)
{
    double m = 0, s = 0;
    for (int64_t i = 0; i < n; i++) s = fmax(s, fabs(a[i]));
    for (int64_t i = 0; i < n; i++) m = fmax(m, isnan(a[i]) || isnan(b[i]) ? 1e30 : fabs(a[i] - b[i]));
    return m / (s + 1e-30);
}

enum { CH = 16 };
static nt W[6];
/* a parameter's values rounded onto e2m1's grid under one power of two (closed under any smaller block scale; bf16 and e4m3
   hold it too): the block-scaled mma's rounding of the weights, which the reference does not emulate, exact in every NWC_ACT */
static void ongrid(nt w)
{
    const int64_t n = nt_numel(w);
    float *v = malloc((size_t)n * sizeof *v), mx = 0;
    nt_param_get(w, v);
    for (int64_t i = 0; i < n; i++) mx = fmaxf(mx, fabsf(v[i]));
    const float sc = mx > 0 ? exp2f(ceilf(log2f(mx / 6))) : 1;
    for (int64_t i = 0; i < n; i++) v[i] = e2m1_dec(e2m1_rn(v[i] / sc)) * sc;
    nt_param_set(w, v);
    free(v);
}
static void params(void)
{
    const int64_t sh[6][5] = {{CH, 2, 3, 3, 3}, {CH, CH, 3, 3, 3}, {CH, CH, 3, 3, 3}, {CH, 2 * CH, 3, 3, 3}, {2, CH, 1, 1, 1}, {CH, CH, 3, 3, 3}};
    for (int i = 0; i < 6; i++) {
        char nm[32];
        snprintf(nm, sizeof nm, "sp_w%d", i);
        W[i] = nt_param(nm, 5, sh[i]);
        nt_init_he(W[i], sh[i][1] * sh[i][2] * sh[i][3] * sh[i][4], 7 + (uint64_t)i);
        ongrid(W[i]);
    }
}
static nt cv(nt x, nt w, int s)
{
    const int k = (int)nt_dim(w, 2), p[3] = {k / 2, k / 2, k / 2}, st[3] = {s, s, s};
    return nt_conv(x, w, st, p, nullptr, 1);
}
/* a small U-Net: stem, a stride-2 conv (mask at /2), a conv at /4 after a pool (blocks under 2 voxels: the mask pooled),
   nearest up, concat, group norm, a 1^3 head */
static nt unet(void *ctx, nt x)
{
    (void)ctx;
    nt a = nt_relu(cv(x, W[0], 1));
    nt b = nt_relu(cv(a, W[1], 2));
    nt c = nt_relu(cv(nt_max_pool(b, (int[]){2, 2, 2}, nullptr, nullptr), W[2], 1));
    nt u = nt_upsample_nearest(nt_upsample_nearest(c, (int[]){2, 2, 2}), (int[]){2, 2, 2});
    nt d = cv(nt_concat(2, (nt[]){u, a}, 1), W[3], 1);
    d = nt_relu(nt_adds(nt_group_norm_frozen(d, 4, nullptr, nullptr, nullptr, nullptr, 1e-5), 0.1));   /* (a zero tile's response is not 0) */
    return cv(nt_relu(cv(d, W[5], 1)), W[4], 1);
}

/* the net under a block mask on backend bk: output, and the gradients of sum(y r) w.r.t. the weights and the input */
static float *run(int bk, const char *prec, const float *x, const float *m, const float *r, const int64_t *S, int B, int64_t *len)
{
    nwc_set_backend(bk);
    if (prec) setenv("NWC_GEMM", prec, 1);
    params();
    nt_step_begin();
    const int64_t nb[3] = {(S[0] + B - 1) / B, (S[1] + B - 1) / B, (S[2] + B - 1) / B};
    nt X = nt_input(NT_F32, 5, (int64_t[]){1, 2, S[0], S[1], S[2]}, x);
    if (m) nt_sparse_begin(nt_input(NT_F32, 5, (int64_t[]){1, 1, nb[0], nb[1], nb[2]}, m), B, S);
    nt y = unet(nullptr, X);
    nt_sparse_end();
    const int64_t ny = nt_numel(y), nw = nt_numel(W[0]) + nt_numel(W[1]) + nt_numel(W[3]), nx = nt_numel(X);
    nt R = nt_input(NT_F32, 5, (int64_t[]){1, 2, nt_dim(y, 2), nt_dim(y, 3), nt_dim(y, 4)}, r), g[4];
    nt_grad(nt_sum_all(nt_mul(y, R)), 4, (nt[]){W[0], W[1], W[3], X}, g);
    *len = ny + nw + nx;
    float *o = malloc((size_t)*len * sizeof *o), *p = o;
    nt_out(y, p), p += ny;
    for (int i = 0; i < 4; i++) nt_out(g[i], p), p += nt_numel(g[i]);
    nt_step_end();
    nt_free_all();
    unsetenv("NWC_GEMM");
    return o;
}

static int test_sparse_conv(void)
{
    const int bk = env_backend();
    if (bk == BK_REF) return NWC_SKIP;
    const int64_t S[3] = {24, 32, 40}, nv = 2 * S[0] * S[1] * S[2];
    const int B = 8;
    const int64_t nb[3] = {3, 4, 5}, NB = 60;
    float *x = malloc((size_t)nv * sizeof *x), *r = malloc((size_t)nv * sizeof *r), m[60];
    for (int64_t i = 0; i < nv; i++) x[i] = (float)sin(i * 0.731), r[i] = (float)cos(i * 0.377);
    int na = 0;
    for (int i = 0; i < NB; i++) m[i] = (float)(i * 5 % 7 < 3), na += m[i] != 0;
    int bad = 0;
    for (int p = 0; p < (bk == BK_GPU ? 2 : 1); p++) {
        const char *prec = bk == BK_GPU ? (p ? "f32" : "bf16") : nullptr;
        int64_t n;
        float *ref = run(BK_REF, nullptr, x, m, r, S, B, &n), *got = run(bk, prec, x, m, r, S, B, &n), *dense = run(bk, prec, x, nullptr, r, S, B, &n);
        /* the direct conv's skipped tiles against the same masked graph computed in full (NWC_NO_SPARSE=1): equal, in bf16 too */
        setenv("NWC_NO_SPARSE", "1", 1);
        float *full = run(bk, prec, x, m, r, S, B, &n);
        unsetenv("NWC_NO_SPARSE");
        /* the output, then the gradients (looser: a max pool's ties among the masked zeros may route a gradient either way) */
        const int64_t ny = 2 * S[0] * S[1] * S[2];
        const double e = reldiff(ref, got, ny), eg = reldiff(ref + ny, got + ny, n - ny), ed = reldiff(ref, dense, ny), es = reldiff(full, got, ny);
        const int b16 = prec && !strcmp(prec, "bf16");
        printf("  %s, %d of %lld blocks active: masked vs reference: y %.1e, gradients %.1e (dense y differs by %.1e); skipping vs not %.1e\n",
               prec ? prec : "cpu", na, (long long)NB, e, eg, ed, es);
        bad |= !(e < (b16 ? 3e-2 : 1e-5)) || !(eg < (b16 ? 0.5 : 2e-2)) || !(ed > 0.1) || !(es < 1e-6);
        free(ref), free(got), free(dense), free(full);
    }
    (void)nb;
    free(x), free(r);
    env_backend();
    return bad;
}
NWC_TEST_F(sparse_conv, NWC_T_QUICK | NWC_T_PLAIN);   /* (it sets NWC_GEMM itself, f32 the unset one) */

/* a volume of zeros but a blob; a coarse mask over it at 1/8 */
static void blob(float *v, const int64_t *s, uint8_t *m, const int64_t *ms)
{
    memset(m, 0, (size_t)(ms[0] * ms[1] * ms[2]));
    for (int64_t z = 0; z < s[0]; z++)
        for (int64_t y = 0; y < s[1]; y++)
            for (int64_t x = 0; x < s[2]; x++) {
                const double d = (z - 20.0) * (z - 20.0) + (y - 30.0) * (y - 30.0) + (x - 12.0) * (x - 12.0);
                const int in = d < 100;
                const int64_t i = (z * s[1] + y) * s[2] + x;
                v[i] = in ? (float)(1 + sin(i * 0.731)) : 0.0f, v[s[0] * s[1] * s[2] + i] = in ? (float)cos(i * 0.37) : 0.0f;
                if (in) m[(z / 8 * ms[1] + y / 8) * ms[2] + x / 8] = 1;
            }
}

/* part 0: the dense run and the masks, thresholds, batches; part 1: small tiles; part 2: block-sparse tiles (three tests, side
   by side under nwc test -j) */
static int sparse_tile_part(int part)
{
    const int bk = env_backend();
    if (bk == BK_REF) return NWC_SKIP;
    const int64_t s[3] = {64, 72, 96}, V = s[0] * s[1] * s[2], ms[3] = {8, 9, 12};
    float *v = malloc((size_t)(2 * V) * sizeof *v), *dense = malloc((size_t)(2 * V) * sizeof *dense), *got = malloc((size_t)(2 * V) * sizeof *got);
    uint8_t *m = malloc((size_t)(ms[0] * ms[1] * ms[2]));
    blob(v, s, m, ms);
    params();
    int bad = 0;
    nt_vol_opts d = {.cin = 2, .src = v, .shape = {s[0], s[1], s[2]}, .dst = dense, .tile = {32, 32, 32}};
    if (!part && nt_infer_volume(unet, nullptr, &d)) return 1;
    /* a coarse mask (dilated by 1), the net's zero response; then 0 for skipped tiles, against the dense run made 0 where
       the mask skips; the threshold; a zarr mask */
    char dir[] = "/tmp/nwc_sparse_XXXXXX", mz[64];
    if (!mkdtemp(dir)) return 1;
    snprintf(mz, sizeof mz, "%s/m", dir);
    float *mf = malloc((size_t)(ms[0] * ms[1] * ms[2]) * sizeof *mf);
    for (int64_t i = 0; i < ms[0] * ms[1] * ms[2]; i++) mf[i] = m[i];
    bad |= nt_zarr_write(mz, ms, (int64_t[]){4, 4, 4}, mf) != 0;
    /* also batches of tiles (contiguous [B][cin][tile] inputs), with the threshold dropping tiles out of a batch */
    for (int c = 0; c < (part ? 0 : 6); c++) {
        nt_vol_opts o = d;
        o.dst = got;
        if (c == 0 || c == 4) o.mask = m, memcpy(o.mask_shape, ms, sizeof ms), o.empty = NT_EMPTY_NET;
        if (c == 1 || c == 5) o.skip_below = 1, o.empty = NT_EMPTY_NET;
        if (c == 2) o.mask_zarr = mz, o.empty = NT_EMPTY_NET;
        if (c == 3) o.mask = m, memcpy(o.mask_shape, ms, sizeof ms), o.mask_dilate = -1;
        if (c == 4) o.batch = 3;
        if (c == 5) o.batch = 2, o.mask_zarr = mz;
        if (nt_infer_volume(unet, nullptr, &o)) return 1;
        double e = reldiff(dense, got, 2 * V);
        if (c == 3) {   /* zero mode: outputs at the blob's voxels are the dense ones (their tiles all run), and some are 0 */
            int64_t z = 0;
            e = 0;
            for (int64_t i = 0; i < 2 * V; i++) {
                z += got[i] == 0.0f && dense[i] != 0.0f;
                if (v[i % V] != 0.0f) e = fmax(e, fabs(got[i] - dense[i]));
            }
            bad |= !z;
        }
        static const char *const what[6] = {"host mask", "threshold", "zarr mask", "host mask, no dilation, zeros", "host mask, batches of 3",
                                            "zarr mask + threshold, batches of 2"};
        printf("  %s: %lld tiles run (a %lld-tile grid)%s: vs dense %.1e\n", what[c], (long long)o.tiles_run, (long long)o.ntiles,
               o.stored ? ", stored" : "", e);
        bad |= !(e <= 1e-5) || o.tiles_skipped < o.ntiles / 2 || o.tiles_skipped == o.ntiles || !o.stored;
    }
    if (part == 1) {   /* small tiles (28), in batches of 4: against dense at the same tile */
        float *d24 = malloc((size_t)(2 * V) * sizeof *d24);
        nt_vol_opts o = d;
        o.tile[0] = o.tile[1] = o.tile[2] = 28, o.dst = d24;
        if (nt_infer_volume(unet, nullptr, &o)) return 1;
        nt_vol_opts q = o;
        q.dst = got, q.mask = m, memcpy(q.mask_shape, ms, sizeof ms), q.empty = NT_EMPTY_NET, q.batch = 4;
        if (nt_infer_volume(unet, nullptr, &q)) return 1;
        const double e = reldiff(d24, got, 2 * V);
        printf("  tiles of 28, host mask, batches of 4: %lld tiles run (a %lld-tile grid): vs dense %.1e\n", (long long)q.tiles_run, (long long)q.ntiles, e);
        bad |= !(e <= 1e-5) || !q.stored || q.tiles_run >= q.ntiles;
        free(d24);
    }
    /* block-sparse tiles: the same on the reference */
    if (part == 2 && bk != BK_REF) {   /* (on a 32x32x48 crop around the blob: the reference is slow) */
        const int64_t cs[3] = {32, 32, 48}, c0[3] = {4, 14, 0}, CV = cs[0] * cs[1] * cs[2];
        float *cv_ = malloc((size_t)(2 * CV) * sizeof *cv_), *rf = malloc((size_t)(2 * CV) * sizeof *rf);
        for (int64_t c = 0; c < 2; c++)
            for (int64_t z = 0; z < cs[0]; z++)
                for (int64_t y = 0; y < cs[1]; y++)
                    memcpy(cv_ + ((c * cs[0] + z) * cs[1] + y) * cs[2], v + ((c * s[0] + z + c0[0]) * s[1] + y + c0[1]) * s[2] + c0[2], (size_t)cs[2] * sizeof *v);
        nt_vol_opts o = d;
        o.src = cv_, memcpy(o.shape, cs, sizeof cs);
        o.dst = got, o.block = 8, o.skip_below = 1, o.empty = NT_EMPTY_NET;
        if (bk == BK_GPU) setenv("NWC_GEMM", "f32", 1);
        if (nt_infer_volume(unet, nullptr, &o)) return 1;
        nwc_set_backend(BK_REF);
        nt_vol_opts q = o;
        q.dst = rf;
        if (nt_infer_volume(unet, nullptr, &q)) return 1;
        env_backend();
        unsetenv("NWC_GEMM");
        const double e = reldiff(rf, got, 2 * CV);
        printf("  block-sparse (8^3, %.0f%% of blocks active, a 32x32x48 crop): vs reference %.1e\n", 100 * o.block_frac, e);
        bad |= !(e < 1e-4) || !(o.block_frac > 0 && o.block_frac < 1);
        free(rf), free(cv_);
    }
    for (int z = 0; z < 2; z++)
        for (int y = 0; y < 3; y++)
            for (int x = 0; x < 3; x++) {
                char f[120];
                snprintf(f, sizeof f, "%s/%d.%d.%d", mz, z, y, x), unlink(f);
            }
    char f[120];
    snprintf(f, sizeof f, "%s/.zarray", mz), unlink(f), rmdir(mz), rmdir(dir);
    nt_free_all();
    free(v), free(dense), free(got), free(m), free(mf);
    return bad;
}
static int test_sparse_tile(void) { return sparse_tile_part(0); }
NWC_TEST_F(sparse_tile, NWC_T_QUICK);
static int test_sparse_tile2(void) { return sparse_tile_part(1); }
NWC_TEST_F(sparse_tile2, NWC_T_QUICK);
static int test_sparse_tile3(void) { return sparse_tile_part(2); }   /* (its own test: sparse_tile2 was the quick suite's longest) */
NWC_TEST_F(sparse_tile3, NWC_T_QUICK);
