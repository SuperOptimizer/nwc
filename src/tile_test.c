/* Whole-volume inference (tile.c): the field analysis of known nets (halo, period, statistics), and tiled runs - forced small
   tiles, a tile chosen under a small memory budget, gaussian blending, zarr in and out - equal to the net run on the whole
   volume in one step. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "jit.h"
#include "nt_data.h"

typedef struct { int kind; nt w[8], g; } net_t;
enum { CH = 4 };

static nt conv(nt x, nt w, int s)
{
    const int k = (int)nt_dim(w, 2), p[3] = {k / 2, k / 2, k / 2}, st[3] = {s, s, s};
    return nt_conv(x, w, st, p, nullptr, 1);
}
/* 0: two 3^3 convs; 1: a small U-Net (stride-2 conv down, max pool, trilinear and nearest up, concat); 2: conv + group norm;
   3: conv + window attention (windows of 4) */
static nt net(void *ctx, nt x)
{
    net_t *n = ctx;
    switch (n->kind) {
    case 0: return conv(nt_relu(conv(x, n->w[0], 1)), n->w[1], 1);
    case 1: {
        nt a = nt_relu(conv(x, n->w[0], 1));                       /* [CH] full */
        nt b = nt_relu(conv(a, n->w[2], 2));                       /* [CH] /2 */
        nt c = nt_max_pool(b, (int[]){2, 2, 2}, nullptr, nullptr);  /* /4 */
        c = nt_relu(conv(c, n->w[3], 1));
        nt u = nt_upsample_nearest(c, (int[]){2, 2, 2});           /* /2 */
        u = nt_relu(conv(nt_concat(2, (nt[]){u, b}, 1), n->w[4], 1));
        nt v = nt_upsample_linear(u, (int64_t[]){nt_dim(a, 2), nt_dim(a, 3), nt_dim(a, 4)}, 0);
        return conv(nt_concat(2, (nt[]){v, a}, 1), n->w[5], 1);    /* [2] full */
    }
    case 2: return conv(nt_relu(nt_group_norm(conv(x, n->w[0], 1), 2, nullptr, nullptr, 1e-5)), n->w[1], 1);
    default: {
        nt h = conv(x, n->w[0], 1);   /* [1][CH][D][H][W] -> [1][D][H][W][CH] */
        h = nt_permute(h, (int[]){0, 2, 3, 4, 1});
        nt a = nt_window_attention(h, h, h, (int[]){4, 4, 4}, nullptr);
        return nt_permute(a, (int[]){0, 4, 1, 2, 3});
    }
    }
}

static void make(net_t *n, int kind)
{
    n->kind = kind;
    const int64_t sh[8][5] = {{CH, 1, 3, 3, 3}, {2, CH, 3, 3, 3}, {CH, CH, 3, 3, 3}, {CH, CH, 3, 3, 3}, {CH, 2 * CH, 3, 3, 3}, {2, 2 * CH, 3, 3, 3}};
    for (int i = 0; i < 6; i++) {
        char nm[32];
        snprintf(nm, sizeof nm, "tile%d_w%d", kind, i);
        n->w[i] = nt_param(nm, 5, sh[i]);
        nt_init_he(n->w[i], sh[i][1] * 27, 100 * kind + i);
    }
}

static void volume(float *v, const int64_t *s)
{
    for (int64_t i = 0; i < s[0] * s[1] * s[2]; i++) v[i] = (float)(sin(i * 0.731) + 0.5 * cos(i * 0.0137));
}

/* the net on the whole volume, one step */
static float *whole(net_t *n, const float *v, const int64_t *s, int64_t *outn)
{
    nt_step_begin();
    nt y = net(n, nt_input(NT_F32, 5, (int64_t[]){1, 1, s[0], s[1], s[2]}, v));
    *outn = nt_numel(y);
    float *o = malloc((size_t)*outn * sizeof *o);
    nt_out(y, o);
    nt_step_end();
    return o;
}

/* the backend NWC_BACKEND names (an earlier test may have left another) */
static int env_backend(void)
{
    nwc_set_backend(nwc_backend_default());
    return nwc_backend();
}

static double maxdiff(const float *a, const float *b, int64_t n)
{
    double m = 0, s = 0;
    for (int64_t i = 0; i < n; i++) s = fmax(s, fabs(a[i]));
    for (int64_t i = 0; i < n; i++) m = fmax(m, isnan(b[i]) ? 1e30 : fabs(a[i] - b[i]));
    return m / (s + 1e-30);
}

static int test_tile_field(void)
{
    const int64_t want[4][3] = {{2, 2, 1}, {0, 0, 4}, {2, 2, 1}, {4, 4, 4}};   /* halo lo, hi, period (U-Net: checked loosely) */
    int bad = 0;
    for (int kind = 0; kind < 4; kind++) {
        net_t n;
        make(&n, kind);
        nt_vol_opts o = {.cin = 1, .shape = {64, 64, 64}};
        if (nt_net_field(net, &n, &o)) return 1;
        printf("  net %d: cout %d exact %d halo %lld/%lld %lld/%lld %lld/%lld period %lld %lld %lld\n", kind, o.cout, o.exact, (long long)o.halo_lo[0],
               (long long)o.halo_hi[0], (long long)o.halo_lo[1], (long long)o.halo_hi[1], (long long)o.halo_lo[2], (long long)o.halo_hi[2],
               (long long)o.align[0], (long long)o.align[1], (long long)o.align[2]);
        for (int a = 0; a < 3; a++) {
            bad |= o.align[a] != want[kind][2] || o.scale_num[a] != o.scale_den[a];
            if (kind != 1) bad |= o.halo_lo[a] != want[kind][0] || o.halo_hi[a] != want[kind][1];
            else bad |= o.halo_lo[a] < 8 || o.halo_hi[a] < 8 || o.halo_lo[a] > 24 || o.halo_hi[a] > 24;
        }
        bad |= o.exact != (kind != 2);
    }
    return bad;
}
NWC_TEST_F(tile_field, NWC_T_QUICK | NWC_T_PLAIN);   /* (the tiling's geometry and exactness, in f32) */

/* the field analysis reused across calls (tile.c analyse): the same results as analysing each call, over nets that share a context
   pointer and a run of shapes; the kinds alternate so a reuse across nets would show */
static int test_tile_field_cache(void)
{
    const int64_t sh[4][3] = {{64, 64, 64}, {40, 48, 36}, {64, 64, 64}, {200, 72, 40}};
    const char *pv = getenv("NWC_FIELD_CACHE");
    char *keep = pv ? strdup(pv) : nullptr;
    int bad = 0;
    net_t n;
    for (int rep = 0; rep < 2; rep++)
        for (int kind = 0; kind < 4; kind++) {
            make(&n, kind);
            for (int s = 0; s < 4; s++) {
                nt_vol_opts o[2];
                for (int c = 0; c < 2; c++) {
                    if (c) setenv("NWC_FIELD_CACHE", "0", 1);
                    else unsetenv("NWC_FIELD_CACHE");
                    o[c] = (nt_vol_opts){.cin = 1, .shape = {sh[s][0], sh[s][1], sh[s][2]}};
                    if (nt_net_field(net, &n, &o[c])) return 1;
                }
                const int d = o[0].cout != o[1].cout || o[0].exact != o[1].exact || memcmp(o[0].halo_lo, o[1].halo_lo, sizeof o[0].halo_lo) ||
                              memcmp(o[0].halo_hi, o[1].halo_hi, sizeof o[0].halo_hi) || memcmp(o[0].align, o[1].align, sizeof o[0].align) ||
                              memcmp(o[0].scale_num, o[1].scale_num, sizeof o[0].scale_num) || memcmp(o[0].scale_den, o[1].scale_den, sizeof o[0].scale_den);
                if (d) printf("  net %d shape %lldx%lldx%lld: the reused field differs\n", kind, (long long)sh[s][0], (long long)sh[s][1], (long long)sh[s][2]);
                bad |= d;
            }
        }
    if (keep) setenv("NWC_FIELD_CACHE", keep, 1), free(keep);
    else unsetenv("NWC_FIELD_CACHE");
    return bad;
}
NWC_TEST_F(tile_field_cache, NWC_T_QUICK | NWC_T_PLAIN);

static int test_tile_infer(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    const int64_t s[3] = {40, 48, 36};
    const int64_t V = s[0] * s[1] * s[2];
    float *v = malloc((size_t)V * sizeof *v);
    volume(v, s);
    int bad = 0;
    for (int kind = 1; kind < 4; kind += 2) {
        net_t n;
        make(&n, kind);
        int64_t on;
        float *ref = whole(&n, v, s, &on);
        const int64_t full = (int64_t)nt_mem_last().arena;
        float *got = malloc((size_t)on * sizeof *got);
        /* forced tiles, constant and gaussian blending */
        for (int bl = 0; bl < 2; bl++) {
            nt_vol_opts o = {.cin = 1, .src = v, .shape = {s[0], s[1], s[2]}, .dst = got, .tile = {24, 24, 32}, .blend = bl, .overlap = bl ? 0.3 : 0};
            memset(got, 0, (size_t)on * sizeof *got);
            if (nt_infer_volume(net, &n, &o)) return 1;
            const double e = maxdiff(ref, got, on);
            printf("  net %d tile %lldx%lldx%lld, %lld tiles, %s: max rel diff %.1e\n", kind, (long long)o.tile_used[0], (long long)o.tile_used[1],
                   (long long)o.tile_used[2], (long long)o.ntiles, bl ? "gaussian, overlap .3" : "constant", e);
            bad |= e > 1e-5 || o.ntiles < 4 || !o.exact;
        }
        /* chosen under a budget: the whole volume's program does not fit, a smaller tile does */
        nt_vol_opts o = {.cin = 1, .src = v, .shape = {s[0], s[1], s[2]}, .dst = got, .vram = full / 2 + nwc_persist_bytes()};
        if (nt_infer_volume(net, &n, &o)) return 1;
        const double e = maxdiff(ref, got, on);
        printf("  net %d budget %.2f MB (whole volume %.2f): tile %lldx%lldx%lld, %.2f MB, %lld tiles: max rel diff %.1e\n", kind, o.vram / 1e6,
               (full + nwc_persist_bytes()) / 1e6, (long long)o.tile_used[0], (long long)o.tile_used[1], (long long)o.tile_used[2], o.peak_bytes / 1e6,
               (long long)o.ntiles, e);
        bad |= e > 1e-5 || o.ntiles < 2 || o.peak_bytes > o.vram;
        free(ref), free(got);
    }
    free(v);
    return bad;
}
NWC_TEST_F(tile_infer, NWC_T_QUICK | NWC_T_PLAIN);

/* dst_u8 (n2i's on-device u8 output): the identity at the input's scale gives back the input's bytes, in one step and through
   nt_infer_volume; a conv net's bytes are the host rule on its f32 output (up to a level on a rounding edge: the u8 program fuses
   the rule into the net's last kernel, which may round y differently) */
static const float U8LO = -0.25f, U8K = 0.75f / 255;
static nt u8net(void *ctx, nt x)
{
    nt y = nt_adds(nt_muls(x, U8K), U8LO);
    return ctx ? nt_add(y, conv(x, nt_input(NT_F32, 5, (int64_t[]){1, 1, 3, 3, 3}, ctx), 1)) : y;
}
static int test_tile_u8(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    const int64_t s[3] = {32, 40, 24}, n = s[0] * s[1] * s[2];
    uint8_t *v = malloc((size_t)n), *got = calloc((size_t)n, 1);
    float *y = malloc((size_t)n * sizeof *y), w[27];
    for (int64_t i = 0; i < n; i++) v[i] = (uint8_t)((i * 2654435761u) >> 13);
    for (int i = 0; i < 27; i++) w[i] = 2e-5f * (float)((i * 7) % 11 - 5);
    nt_step_begin();   /* one step: u8 in, the rule, u8 out */
    nt x8 = nt_input(NT_U8, 5, (int64_t[]){1, 1, s[0], s[1], s[2]}, v);
    nt q = nt_clamp(nt_adds(nt_div(nt_adds(u8net(nullptr, nt_cast(x8, NT_F32)), -(double)U8LO), nt_const(U8K)), 0.5), 0, 255);
    nt_out_u8(nt_cast(q, NT_U8), got);
    nt_step_end();
    nt_out_u8_done(got);
    int64_t d = 0;
    for (int64_t i = 0; i < n; i++) d += got[i] != v[i];
    printf("  identity, one step: %lld of %lld differ\n", (long long)d, (long long)n);
    int bad = d != 0;
    for (int k = 0; k < 2; k++) {
        nt_vol_opts o = {.cin = 1, .src_u8 = v, .shape = {s[0], s[1], s[2]}, .dst_u8 = got, .u8_lo = U8LO, .u8_k = U8K, .tile = {16, 16, 16}};
        memset(got, 0, (size_t)n);
        bad |= nt_infer_volume(u8net, k ? w : nullptr, &o) != 0;
        int64_t ntl = o.ntiles, d1 = 0, dm = 0;
        if (k) {   /* the reference: the f32 output, the host rule */
            nt_vol_opts f = {.cin = 1, .src_u8 = v, .shape = {s[0], s[1], s[2]}, .dst = y, .tile = {16, 16, 16}};
            bad |= nt_infer_volume(u8net, w, &f) != 0;
        }
        for (int64_t i = 0; i < n; i++) {
            int e = v[i];
            if (k && y[i] != 0.0f) {
                const float l = (y[i] - U8LO) / U8K + 0.5f;
                e = l < 0 ? 0 : l > 255 ? 255 : (int)l;
            }
            const int a = abs(got[i] - e);
            d1 += a != 0, dm = a > dm ? a : dm;
        }
        printf("  %s, %lld tiles: %lld of %lld differ, by %lld at most\n", k ? "conv net" : "identity", (long long)ntl, (long long)d1, (long long)n, (long long)dm);
        bad |= k ? dm > 1 || d1 > n / 1000 : d1 != 0;
    }
    free(v), free(got), free(y);
    return bad;
}
NWC_TEST_F(tile_u8, NWC_T_QUICK | NWC_T_PLAIN);

/* zarr in, zarr out */
static int test_tile_zarr(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    char dir[] = "/tmp/nwc_tile_XXXXXX", in[64], out[80];
    if (!mkdtemp(dir)) return 1;
    snprintf(in, sizeof in, "%s/in", dir), snprintf(out, sizeof out, "%s/out", dir);
    const int64_t s[3] = {32, 40, 24}, ch[3] = {16, 16, 16};
    float *v = malloc((size_t)(s[0] * s[1] * s[2]) * sizeof *v);
    volume(v, s);
    int bad = nt_zarr_write(in, s, ch, v) != 0;
    net_t n;
    make(&n, 0);
    int64_t on;
    float *ref = whole(&n, v, s, &on);
    nt_arr *a = nt_arr_open(in);
    if (!a) return 1;
    nt_vol_opts o = {.cin = 1, .arr = &a, .dst_zarr = out, .tile = {16, 16, 16}};
    bad |= nt_infer_volume(net, &n, &o) != 0;
    float *got = malloc((size_t)on * sizeof *got);
    for (int c = 0; c < 2; c++) {
        char p[100];
        snprintf(p, sizeof p, "%s/%d", out, c);
        nt_arr *b = nt_arr_open(p);
        if (!b) return 1;
        bad |= nt_arr_read(b, (int64_t[]){0, 0, 0, s[0], s[1], s[2]}, NT_D_F32, got + c * s[0] * s[1] * s[2]) != 0;
        nt_arr_close(b);
    }
    const double e = maxdiff(ref, got, on);
    printf("  zarr in / out, %lld tiles: max rel diff %.1e\n", (long long)o.ntiles, e);
    bad |= e > 1e-5;
    nt_arr_close(a);
    /* (the test's files: chunk names are known) */
    for (int c = -1; c < 2; c++) {
        char d[100], f[140];
        if (c < 0) snprintf(d, sizeof d, "%s", in);
        else snprintf(d, sizeof d, "%s/%d", out, c);
        for (int z = 0; z < 4; z++)
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 4; x++) snprintf(f, sizeof f, "%s/%d.%d.%d", d, z, y, x), unlink(f);
        snprintf(f, sizeof f, "%s/.zarray", d), unlink(f), rmdir(d);
    }
    rmdir(out), rmdir(dir);
    free(v), free(ref), free(got);
    return bad;
}
NWC_TEST_F(tile_zarr, NWC_T_QUICK);
