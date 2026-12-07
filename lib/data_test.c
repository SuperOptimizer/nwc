/* nt_data: zarr v2/v3 reads (raw, zstd, blosc, zlib), conversions, input tensors, the crop sampler. The test writes its own zarrs. */
#include <blosc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <zlib.h>
#include <zstd.h>
#include <sys/stat.h>
#include "../src/nwc.h"
#include "nt_data.h"

enum { SZ = 10, SY = 13, SX = 17, CZ = 4, CY = 5, CX = 6 };
enum { RAW, ZSTD, BLOSC, ZLIB };

static uint16_t val(int z, int y, int x) { return (uint16_t)(z * 1000 + y * 20 + x + 3); }   /* < 65536, nonzero */

static char made[256][300];
static int nmade, ndirs;
static char dirs[256][300];

static void mk(const char *p)
{
    mkdir(p, 0755);
    snprintf(dirs[ndirs++], 300, "%s", p);
}
static void put(const char *p, const void *d, size_t n)
{
    FILE *f = fopen(p, "wb");
    if (f) fwrite(d, 1, n, f), fclose(f);
    snprintf(made[nmade++], 300, "%s", p);
}
static void cleanup(void)
{
    for (int i = 0; i < nmade; i++) unlink(made[i]);
    for (int i = ndirs - 1; i >= 0; i--) rmdir(dirs[i]);
    nmade = ndirs = 0;
}

/* encode one chunk (type T = u16 or u8 elements, es bytes) */
static void *enc(int codec, const void *src, size_t n, size_t es, size_t *out)
{
    void *dst = malloc(n + n / 2 + 1024);
    switch (codec) {
    case RAW: memcpy(dst, src, n), *out = n; break;
    case ZSTD: *out = ZSTD_compress(dst, n + n / 2 + 1024, src, n, 3); break;
    case BLOSC: *out = (size_t)blosc_compress_ctx(5, 1, es, n, src, dst, n + 1024, "lz4", 0, 1); break;
    case ZLIB: {
        uLongf l = (uLongf)(n + n / 2 + 1024);
        compress(dst, &l, src, (uLong)n);
        *out = l;
        break;
    }
    }
    return dst;
}

/* a 10x13x17 u16 array in 4x5x6 chunks; v3 or v2; the chunk (1,1,1) is left out (reads as the fill value 7) */
static void make(const char *dir, int v3, int codec, int slash)
{
    mk(dir);
    char p[400];
    const char *cn[] = {"", "zstd", "blosc", "gzip"};
    char meta[1200];
    if (!v3) {
        const char *cj[] = {"null", "{\"id\":\"zstd\",\"level\":3}", "{\"id\":\"blosc\",\"cname\":\"lz4\",\"clevel\":5,\"shuffle\":1}", "{\"id\":\"zlib\",\"level\":6}"};
        snprintf(meta, sizeof meta, "{\"zarr_format\":2,\"shape\":[%d,%d,%d],\"chunks\":[%d,%d,%d],\"dtype\":\"<u2\",\"compressor\":%s,\"fill_value\":7,\"order\":\"C\",\"filters\":null%s}", SZ, SY, SX, CZ, CY, CX, cj[codec], slash ? ",\"dimension_separator\":\"/\"" : "");
        snprintf(p, sizeof p, "%s/.zarray", dir);
    } else {
        char cod[300] = "{\"name\":\"bytes\",\"configuration\":{\"endian\":\"little\"}}";
        if (codec) snprintf(cod + strlen(cod), 200, ",{\"name\":\"%s\",\"configuration\":{\"level\":3}}", cn[codec]);
        snprintf(meta, sizeof meta, "{\"zarr_format\":3,\"node_type\":\"array\",\"shape\":[%d,%d,%d],\"data_type\":\"uint16\",\"chunk_grid\":{\"name\":\"regular\",\"configuration\":{\"chunk_shape\":[%d,%d,%d]}},\"chunk_key_encoding\":{\"name\":\"default\",\"configuration\":{\"separator\":\"/\"}},\"fill_value\":7,\"codecs\":[%s]}", SZ, SY, SX, CZ, CY, CX, cod);
        snprintf(p, sizeof p, "%s/zarr.json", dir);
    }
    put(p, meta, strlen(meta));
    if (v3 || slash) {
        snprintf(p, sizeof p, "%s/%s", dir, v3 ? "c" : "0"), mk(p);
    }
    for (int cz = 0; cz < 3; cz++)
        for (int cy = 0; cy < 3; cy++)
            for (int cx = 0; cx < 3; cx++) {
                if (cz == 1 && cy == 1 && cx == 1) continue;
                uint16_t ch[CZ * CY * CX] = {0};
                for (int z = 0; z < CZ; z++)
                    for (int y = 0; y < CY; y++)
                        for (int x = 0; x < CX; x++) {
                            const int Z = cz * CZ + z, Y = cy * CY + y, X = cx * CX + x;
                            ch[(z * CY + y) * CX + x] = Z < SZ && Y < SY && X < SX ? val(Z, Y, X) : 0;   /* padding */
                        }
                size_t n;
                void *e = enc(codec, ch, sizeof ch, 2, &n);
                if (v3) {
                    snprintf(p, sizeof p, "%s/c/%d", dir, cz), mk(p);
                    snprintf(p, sizeof p, "%s/c/%d/%d", dir, cz, cy), mk(p);
                    snprintf(p, sizeof p, "%s/c/%d/%d/%d", dir, cz, cy, cx);
                } else if (slash) {
                    snprintf(p, sizeof p, "%s/%d", dir, cz), mk(p), snprintf(p, sizeof p, "%s/%d/%d", dir, cz, cy), mk(p);
                    snprintf(p, sizeof p, "%s/%d/%d/%d", dir, cz, cy, cx);
                } else snprintf(p, sizeof p, "%s/%d.%d.%d", dir, cz, cy, cx);
                put(p, e, n);
                free(e);
            }
}

static int check_u16(nt_arr *a, const int64_t c[6], int *bad)
{
    const int64_t n = c[3] * c[4] * c[5];
    uint16_t *b = malloc(n * 2);
    if (nt_arr_read(a, c, NT_D_U16, b)) return free(b), printf("  read: %s\n", nt_data_error()), 1;
    int e = 0;
    for (int64_t i = 0; i < n; i++) {
        const int64_t z = c[0] + i / (c[4] * c[5]), y = c[1] + i / c[5] % c[4], x = c[2] + i % c[5];
        int want = z < 0 || y < 0 || x < 0 || z >= SZ || y >= SY || x >= SX ? 0 : val((int)z, (int)y, (int)x);
        if (want && z / CZ == 1 && y / CY == 1 && x / CX == 1) want = 7;
        if (b[i] != want && e++ < 3) printf("  crop(%lld,%lld,%lld): got %d want %d at (%lld,%lld,%lld)\n", (long long)c[0], (long long)c[1], (long long)c[2], b[i], want, (long long)z, (long long)y, (long long)x);
    }
    free(b);
    return *bad |= e;
}

static int test_zarr_read(void)
{
    char root[] = "/tmp/nwc-zarr-XXXXXX";
    if (!mkdtemp(root)) return 1;
    snprintf(dirs[ndirs++], 300, "%s", root);
    int bad = 0;
    struct { int v3, codec, slash; } cfg[] = {{0, RAW, 0}, {0, ZSTD, 0}, {0, BLOSC, 1}, {0, ZLIB, 0}, {1, RAW, 0}, {1, ZSTD, 0}, {1, BLOSC, 0}};
    const int64_t crops[][6] = {{0, 0, 0, SZ, SY, SX}, {3, 4, 5, 5, 6, 7}, {-2, -3, -1, 6, 7, 5}, {8, 11, 15, 6, 6, 6}, {4, 5, 6, 4, 5, 6}, {5, 5, 5, 1, 1, 1}};
    for (int k = 0; k < 7; k++) {
        char d[400];
        snprintf(d, sizeof d, "%s/a%d", root, k);
        make(d, cfg[k].v3, cfg[k].codec, cfg[k].slash);
        nt_arr *a = nt_arr_open(d);
        if (!a) {
            printf("  open %d: %s\n", k, nt_data_error());
            bad = 1;
            continue;
        }
        int64_t sh[3];
        nt_arr_shape(a, sh);
        bad |= sh[0] != SZ || sh[1] != SY || sh[2] != SX;
        for (int i = 0; i < 6; i++) check_u16(a, crops[i], &bad);
        if (k == 0) {   /* conversions and tensors */
            const int64_t c[6] = {1, 2, 3, 2, 2, 2};
            uint8_t u8[8];
            float f[8];
            nt_arr_read(a, c, NT_D_U8, u8);
            nt_arr_read(a, c, NT_D_F32, f);
            for (int i = 0; i < 8; i++) {
                const int z = 1 + i / 4, y = 2 + i / 2 % 2, x = 3 + i % 2;
                bad |= f[i] != val(z, y, x) || u8[i] != 255;   /* values >= 1000 saturate */
            }
            nt_step_begin();
            nt t = nt_arr_input(a, c, NT_F32);
            float g[8];
            nt_read(t, g);
            nt_step_end();
            bad |= memcmp(g, f, sizeof g) != 0;
        }
        nt_arr_close(a);
    }
    bad |= nt_arr_open("/tmp/nwc-no-such-zarr") != 0;
    cleanup();
    return bad;
}
NWC_TEST(zarr_read);

static int test_zarr_sampler(void)
{
    char root[] = "/tmp/nwc-zarr-XXXXXX";
    if (!mkdtemp(root)) return 1;
    snprintf(dirs[ndirs++], 300, "%s", root);
    char d[400];
    snprintf(d, sizeof d, "%s/a", root);
    make(d, 0, ZSTD, 0);
    /* mask: same shape u8 zarr (v2 raw, one chunk), nonzero only for z >= 6 and x < 5 */
    snprintf(d, sizeof d, "%s/m", root);
    mk(d);
    char meta[400], p[420];
    snprintf(meta, sizeof meta, "{\"zarr_format\":2,\"shape\":[%d,%d,%d],\"chunks\":[%d,%d,%d],\"dtype\":\"|u1\",\"compressor\":null,\"fill_value\":0,\"order\":\"C\"}", SZ, SY, SX, SZ, SY, SX);
    snprintf(p, sizeof p, "%s/.zarray", d), put(p, meta, strlen(meta));
    static uint8_t m[SZ * SY * SX];
    for (int z = 0; z < SZ; z++)
        for (int y = 0; y < SY; y++)
            for (int x = 0; x < SX; x++) m[(z * SY + y) * SX + x] = z >= 6 && x < 5;
    snprintf(p, sizeof p, "%s/0.0.0", d), put(p, m, sizeof m);
    snprintf(d, sizeof d, "%s/a", root);
    nt_arr *a = nt_arr_open(d);
    snprintf(d, sizeof d, "%s/m", root);
    nt_arr *mk_ = nt_arr_open(d);
    int bad = !a || !mk_;
    if (!bad) {
        const int64_t sz[3] = {3, 4, 5};
        uint16_t one[60], other[60], ref[60];
        int64_t o1[3], o2[3];
        nt_sampler *s1 = nt_sampler_open(a, mk_, sz, NT_D_U16, 4, 1, 42), *s2 = nt_sampler_open(a, mk_, sz, NT_D_U16, 3, 4, 42);
        bad |= !s1 || !s2;
        for (int i = 0; i < 40 && !bad; i++) {
            bad |= nt_sampler_next(s1, one, o1) || nt_sampler_next(s2, other, o2);
            bad |= memcmp(o1, o2, sizeof o1) || memcmp(one, other, sizeof one);   /* independent of threads and slots */
            const int64_t cz = o1[0] + sz[0] / 2, cx = o1[2] + sz[2] / 2;
            if (cz < 6 || cx >= 5) bad = 1, printf("  center (%lld,%lld) outside the mask\n", (long long)cz, (long long)cx);
            const int64_t cr[6] = {o1[0], o1[1], o1[2], sz[0], sz[1], sz[2]};
            nt_arr_read(a, cr, NT_D_U16, ref);
            bad |= memcmp(ref, one, sizeof ref) != 0;
        }
        if (!bad) {   /* tensors, and different seeds differ */
            nt_step_begin();
            nt t = nt_sampler_input(s1, o1);
            float g[60];
            nt_read(t, g);
            nt_step_end();
            bad |= !t;
            nt_sampler *s3 = nt_sampler_open(a, mk_, sz, NT_D_U16, 2, 2, 43);
            int diff = 0;
            for (int i = 0; i < 8; i++) nt_sampler_next(s3, other, o2), nt_sampler_next(s2, one, o1), diff |= memcmp(o1, o2, sizeof o1) != 0;
            bad |= !diff;
            nt_sampler_close(s3);
        }
        nt_sampler_close(s1), nt_sampler_close(s2);
    }
    nt_arr_close(a), nt_arr_close(mk_);
    cleanup();
    return bad;
}
NWC_TEST(zarr_sampler);
