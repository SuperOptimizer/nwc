/* nt_wds: the pieces villa's Python defines (blake2s, random.Random's shuffle, repr), .sfc reading, upsampling, the index. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "../src/nwc.h"
#include "nt_wds.h"
#include "surfcomp.h"

static int test_wds_python(void)
{
    uint8_t d[32];
    nt_blake2s("abc", 3, d, 32);
    static const uint8_t abc[32] = {0x50, 0x8c, 0x5e, 0x8c, 0x32, 0x7c, 0x14, 0xe2, 0xe1, 0xa7, 0x2b, 0xa3, 0x4e, 0xeb, 0x45, 0x2f,
                                    0x37, 0x45, 0x8b, 0x20, 0x9e, 0xd6, 0x3a, 0x29, 0x4d, 0x99, 0x9b, 0x4c, 0x86, 0x67, 0x59, 0x82};
    if (memcmp(d, abc, 32)) return fprintf(stderr, "blake2s(abc) wrong\n"), 1;
    uint8_t big[200];
    for (int i = 0; i < 200; i++) big[i] = (uint8_t)i;
    nt_blake2s(big, 200, d, 4);   /* hashlib.blake2s(bytes(range(200)), digest_size=4): 66db8db6 */
    if (d[0] != 0x66 || d[1] != 0xdb || d[2] != 0x8d || d[3] != 0xb6) return fprintf(stderr, "blake2s(200, 4) wrong\n"), 1;
    nt_blake2s("PHerc0139/3/1/7", 15, d, 4);
    if (((uint32_t)d[0] | (uint32_t)d[1] << 8 | (uint32_t)d[2] << 16 | (uint32_t)d[3] << 24) != 265699567u) return fprintf(stderr, "tile tag wrong\n"), 1;
    int v[10], w[1000];
    for (int i = 0; i < 10; i++) v[i] = i;
    for (int i = 0; i < 1000; i++) w[i] = i;
    nt_wds_pyshuffle(42, v, 10), nt_wds_pyshuffle(42, w, 1000);
    static const int v0[10] = {7, 3, 2, 8, 5, 6, 9, 4, 0, 1}, w0[8] = {776, 507, 895, 922, 33, 483, 85, 750};
    if (memcmp(v, v0, sizeof v0) || memcmp(w, w0, sizeof w0)) return fprintf(stderr, "shuffle differs from random.Random(42)\n"), 1;
    static const struct { double x; const char *s; } R[] = {{3145.22021484375, "3145.22021484375"}, {1e-05, "1e-05"}, {0.0001, "0.0001"}, {1e16, "1e+16"},
                                                           {123456789012345.6, "123456789012345.6"}, {-0.5, "-0.5"}, {2.0, "2.0"}, {0.1, "0.1"}};
    for (size_t i = 0; i < sizeof R / sizeof *R; i++) {
        char b[64];
        nt_wds_pyfloat(b, sizeof b, R[i].x);
        if (strcmp(b, R[i].s)) return fprintf(stderr, "repr(%.17g): %s, not %s\n", R[i].x, b, R[i].s), 1;
    }
    return 0;
}
NWC_TEST_F(wds_python, NWC_T_QUICK);

/* a 100 x 150 sheet at x = 40 + small waves, vertices 20 voxels apart, the corner block invalid; written as .sfc */
static int write_sheet(const char *path, double x0)
{
    enum { H = 100, W = 150 };
    float *xyz = malloc(sizeof(float) * 3 * H * W);
    uint8_t *ok = malloc(H * W);
    for (int r = 0; r < H; r++)
        for (int c = 0; c < W; c++) {
            float *p = xyz + 3 * (r * W + c);
            p[0] = (float)(x0 + 3 * sin(0.1 * r + 0.05 * c)), p[1] = 20.0f * (float)c + 5, p[2] = 20.0f * (float)r + 7;
            ok[r * W + c] = !(r < 10 && c < 10);
        }
    sfc_channel ch[3] = {0};
    for (int a = 0; a < 3; a++) {
        snprintf(ch[a].name, sizeof ch[a].name, "%c", "xyz"[a]);
        ch[a].width = W, ch[a].height = H, ch[a].dtype = SFC_F32, ch[a].flags = SFC_XYZ | SFC_COORDINATE, ch[a].components = 3, ch[a].component = (uint32_t)a;
        ch[a].tolerance = 0.01;
    }
    char meta[256];
    const int ml = snprintf(meta, sizeof meta, "{\"bbox\": [[%g, 5, 7], [%g, 2985, 1987]], \"scale\": [0.05, 0.05], \"area_vx2\": 5000000.5}", x0 - 3, x0 + 3);
    unlink(path);
    sfc_writer *wr;
    if (sfc_create(path, ch, 3, meta, (size_t)ml, &wr)) return free(xyz), free(ok), -1;
    float blk[64 * 64 * 3];
    uint8_t vb[64 * 64];
    for (int by = 0; by * 64 < H; by++)
        for (int bx = 0; bx * 64 < W; bx++) {
            for (int y = 0; y < 64; y++)
                for (int x = 0; x < 64; x++) {
                    const int r = by * 64 + y < H ? by * 64 + y : H - 1, c = bx * 64 + x < W ? bx * 64 + x : W - 1;
                    memcpy(blk + 3 * (y * 64 + x), xyz + 3 * (r * W + c), 12), vb[y * 64 + x] = by * 64 + y < H && bx * 64 + x < W && ok[r * W + c];
                }
            if (sfc_write_xyz_block(wr, blk, 12, 12 * 64, vb)) return free(xyz), free(ok), -1;
        }
    free(xyz), free(ok);
    return sfc_finish(wr);
}

static int test_wds_surface(void)
{
    char base[200], dir[256], p[300];
    snprintf(base, sizeof base, "%s/nwc_wds_%d", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", (int)getpid());
    snprintf(dir, sizeof dir, "%s/s1/v1", base);
    char cmd[400];
    snprintf(cmd, sizeof cmd, "mkdir -p %s", dir);
    if (system(cmd)) return 1;
    snprintf(p, sizeof p, "%s/a.sfc", dir);
    if (write_sheet(p, 400)) return fprintf(stderr, "sfc write failed\n"), 1;
    snprintf(p, sizeof p, "%s/b.sfc", dir);
    if (write_sheet(p, 520)) return fprintf(stderr, "sfc write failed\n"), 1;
    nt_surf s, u;
    if (nt_surf_read(p, &s)) return fprintf(stderr, "%s\n", nt_wds_error()), 1;
    int bad = s.rows != 100 || s.cols != 150 || s.valid[0] || !s.valid[10 * 150 + 10] || s.xyz[0] != -1.0f || fabs(s.area - 5000000.5) > 0 || s.bbox[4] != 2985;
    double e = 0;
    for (int r = 10; r < 100; r++)
        for (int c = 10; c < 150; c++) e = fmax(e, fabs(s.xyz[3 * (r * 150 + c) + 1] - (20.0 * c + 5)));
    bad |= e > 0.011;
    const int k = nt_surf_upsample_for(s.scale[0]);
    nt_surf_upsample(&s, k, 5, 20, 5, 30, &u);   /* rows 5..20 */
    bad |= k != 7 || u.rows != 15 * 7 + 1 || u.cols != 25 * 7 + 1;
    for (int I = 0; I < u.rows && !bad; I += 7)   /* the original vertices, exactly */
        for (int J = 0; J < u.cols; J += 7) {
            const int64_t o = (5 + I / 7) * 150 + 5 + J / 7;
            bad |= u.valid[I * u.cols + J] != s.valid[o] || memcmp(u.xyz + 3 * (I * u.cols + J), s.xyz + 3 * o, 12);
        }
    bad |= u.valid[(5 * 7 - 1) * u.cols + 4 * 7] || !u.valid[(5 * 7 + 1) * u.cols + 5 * 7 + 3];   /* row 9's quads invalid, row 10's fine */
    nt_surf_free(&u), nt_surf_free(&s);
    if (bad) return fprintf(stderr, "surface read / upsample wrong (y error %g)\n", e), 1;
    char cfg[300], ixp[300];
    snprintf(cfg, sizeof cfg, "%s/cfg.json", base), snprintf(ixp, sizeof ixp, "%s/ix.json", base);
    FILE *f = fopen(cfg, "w");
    fprintf(f, "{\"data\": {\"patches_dir\": [\"%s\"], \"patch_volumes\": [\"vol.zarr\"]}}", dir);
    fclose(f);
    nt_wds_index ix, iy;
    if (nt_wds_index_build(cfg, ixp, 192, 300, 0, &ix) || nt_wds_index_load(ixp, &iy)) return fprintf(stderr, "%s\n", nt_wds_error()), 1;
    /* x 397..523 -> cells 384 (and 576 for b); y 5..2985 -> 16 cells; z 7..1987 -> 11: a 176, b 176 + 176, all n 1 or 2 */
    int n2 = 0, tot = ix.ntrain + ix.nval;
    for (int i = 0; i < ix.ntrain; i++) n2 += ix.train[i].n == 2;
    bad = strcmp(ix.scroll[0].scroll, "s1") || ix.scroll[0].npatch != 2 || tot > 352 || tot < 100 || iy.ntrain != ix.ntrain || iy.nval != ix.nval || n2 == 0;
    for (int i = 0; i < ix.ntrain && !bad; i++) bad |= memcmp(&ix.train[i], &iy.train[i], sizeof ix.train[i]);
    nt_wds_index_free(&ix), nt_wds_index_free(&iy);
    /* 64^3 cells: the bbox spans 2 x 47 x 31; the vertices' cells (x 400 +- 3, 520 +- 3: 6 and 8) are 2 x 47 x 31 too, each
       counted once per patch */
    unlink(ixp);
    if (nt_wds_index_build(cfg, nullptr, 64, 300, NT_WDS_BIG_PATCHES, &ix)) return fprintf(stderr, "%s\n", nt_wds_error()), 1;
    tot = ix.ntrain + ix.nval;
    for (int i = 0; i < ix.ntrain; i++) bad |= ix.train[i].n != 1;
    bad |= tot < 1000 || tot > 2 * 47 * 31;
    nt_wds_index_free(&ix);
    snprintf(cmd, sizeof cmd, "rm -r %s", base);
    if (system(cmd)) return 1;
    return bad ? fprintf(stderr, "index wrong (%d windows)\n", tot), 1 : 0;
}
NWC_TEST_F(wds_surface, NWC_T_QUICK);

/* the feature transform: the nearest mask voxel's distance, against brute force, on a random sparse mask */
static int test_wds_edt(void)
{
    enum { D = 13, H = 17, W = 11 };
    uint8_t m[D * H * W] = {0};
    uint32_t r = 12345;
    for (int i = 0; i < D * H * W; i++) r = r * 1664525u + 1013904223u, m[i] = (r >> 24) < 6;
    int32_t ft[3 * D * H * W];
    nt_wds_feature_transform(m, D, H, W, ft);
    int bad = 0;
    for (int z = 0; z < D; z++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                int best = 1 << 30;
                for (int i = 0; i < D * H * W; i++)
                    if (m[i]) {
                        const int dz = i / (H * W) - z, dy = i / W % H - y, dx = i % W - x, d = dz * dz + dy * dy + dx * dx;
                        best = d < best ? d : best;
                    }
                const int32_t *f = ft + 3 * ((z * H + y) * W + x);
                const int d = (f[0] - z) * (f[0] - z) + (f[1] - y) * (f[1] - y) + (f[2] - x) * (f[2] - x);
                bad += d != best || !m[(f[0] * H + f[1]) * W + f[2]];
            }
    return bad ? fprintf(stderr, "%d voxels' features are not nearest\n", bad), 1 : 0;
}
NWC_TEST_F(wds_edt, NWC_T_QUICK);
