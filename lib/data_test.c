/* nt_data: zarr v2/v3 reads (raw, zstd, blosc, zlib), sharded v3 (crc32c, index at the end / start, absent chunks and shards), volcomp, vc-delta3d (rank 4 by channel), conversions, input tensors, the crop sampler, inference over a sharded volcomp volume. The test writes its own zarrs. */
#include <blosc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <zlib.h>
#include <zstd.h>
#include <sys/stat.h>
#include "../src/jit.h"
#include "nt_data.h"
#include "volcomp.h"
#include "../third_party/vc_delta3d/include/vc_delta3d/codec.h"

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
NWC_TEST_F(zarr_read, NWC_T_QUICK);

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
NWC_TEST_F(zarr_sampler, NWC_T_QUICK);

/* ---- sharded zarr v3 (sharding_indexed), written here: shards of SHZ x SHY x SHX holding chunks of CZ x CY x CX ---- */
enum { SHZ = 8, SHY = 10, SHX = 12 };
static uint32_t tcrc(const uint8_t *b, size_t n)   /* crc32c, bitwise */
{
    uint32_t c = ~0u;
    while (n--) {
        c ^= *b++;
        for (int k = 0; k < 8; k++) c = c & 1 ? c >> 1 ^ 0x82f63b78u : c >> 1;
    }
    return ~c;
}
/* one shard file: chunks enc[i] (null: absent), the index at the end or start, crc32c'd */
static void put_shard(const char *p, int nc, void **enc, const size_t *len, int start)
{
    const size_t il = (size_t)nc * 16 + 4;
    size_t tot = il;
    for (int i = 0; i < nc; i++) tot += enc[i] ? len[i] : 0;
    uint8_t *f = malloc(tot), *ix = start ? f : f + tot - il;
    size_t o = start ? il : 0;
    for (int i = 0; i < nc; i++) {
        uint64_t off = UINT64_MAX, l = UINT64_MAX;
        if (enc[i]) memcpy(f + o, enc[i], len[i]), off = o, l = len[i], o += len[i];
        memcpy(ix + 16 * i, &off, 8), memcpy(ix + 16 * i + 8, &l, 8);
    }
    const uint32_t c = tcrc(ix, il - 4);
    memcpy(ix + il - 4, &c, 4);
    put(p, f, tot);
    free(f);
}
/* the u16 test array (val, fill 7) sharded: inner codec, crc32c after it, index at the end / start; chunk (1,1,1) absent from its
   shard's index and the shard (1,1,1) has no file */
static void make_sharded(const char *dir, int codec, int crc, int start)
{
    mk(dir);
    const char *cn[] = {"", "zstd", "blosc", "gzip"};
    char meta[1600], cod[400] = "{\"name\":\"bytes\",\"configuration\":{\"endian\":\"little\"}}", p[420];
    if (codec) snprintf(cod + strlen(cod), 100, ",{\"name\":\"%s\",\"configuration\":{\"level\":3}}", cn[codec]);
    if (crc) strcat(cod, ",{\"name\":\"crc32c\"}");
    snprintf(meta, sizeof meta,
             "{\"zarr_format\":3,\"node_type\":\"array\",\"shape\":[%d,%d,%d],\"data_type\":\"uint16\",\"chunk_grid\":{\"name\":\"regular\","
             "\"configuration\":{\"chunk_shape\":[%d,%d,%d]}},\"chunk_key_encoding\":{\"name\":\"default\",\"configuration\":{\"separator\":\"/\"}},"
             "\"fill_value\":7,\"codecs\":[{\"name\":\"sharding_indexed\",\"configuration\":{\"chunk_shape\":[%d,%d,%d],\"codecs\":[%s],"
             "\"index_codecs\":[{\"name\":\"bytes\",\"configuration\":{\"endian\":\"little\"}},{\"name\":\"crc32c\"}],\"index_location\":\"%s\"}}]}",
             SZ, SY, SX, SHZ, SHY, SHX, CZ, CY, CX, cod, start ? "start" : "end");
    snprintf(p, sizeof p, "%s/zarr.json", dir), put(p, meta, strlen(meta));
    snprintf(p, sizeof p, "%s/c", dir), mk(p);
    for (int sz = 0; sz < 2; sz++)
        for (int sy = 0; sy < 2; sy++)
            for (int sx = 0; sx < 2; sx++) {
                if (sz == 1 && sy == 1 && sx == 1) continue;
                void *enc_[8] = {0};
                size_t len[8];
                for (int i = 0; i < 8; i++) {
                    const int cz = sz * 2 + i / 4, cy = sy * 2 + i / 2 % 2, cx = sx * 2 + i % 2;
                    if ((cz == 1 && cy == 1 && cx == 1) || cz * CZ >= SZ || cy * CY >= SY || cx * CX >= SX) continue;
                    uint16_t ch[CZ * CY * CX + 2];
                    for (int z = 0; z < CZ; z++)
                        for (int y = 0; y < CY; y++)
                            for (int x = 0; x < CX; x++) {
                                const int Z = cz * CZ + z, Y = cy * CY + y, X = cx * CX + x;
                                ch[(z * CY + y) * CX + x] = Z < SZ && Y < SY && X < SX ? val(Z, Y, X) : 0;
                            }
                    enc_[i] = enc(codec, ch, CZ * CY * CX * 2, 2, &len[i]);
                    if (crc) {
                        enc_[i] = realloc(enc_[i], len[i] + 4);
                        const uint32_t c = tcrc(enc_[i], len[i]);
                        memcpy((uint8_t *)enc_[i] + len[i], &c, 4), len[i] += 4;
                    }
                }
                snprintf(p, sizeof p, "%s/c/%d", dir, sz), mk(p);
                snprintf(p, sizeof p, "%s/c/%d/%d", dir, sz, sy), mk(p);
                snprintf(p, sizeof p, "%s/c/%d/%d/%d", dir, sz, sy, sx);
                put_shard(p, 8, enc_, len, start);
                for (int i = 0; i < 8; i++) free(enc_[i]);
            }
}
/* the shard (1,1,1) is absent: its voxels read as the fill value, like the absent chunk (1,1,1) */
static int check_sharded(nt_arr *a, const int64_t c[6], int *bad)
{
    const int64_t n = c[3] * c[4] * c[5];
    uint16_t *b = malloc(n * 2);
    if (nt_arr_read(a, c, NT_D_U16, b)) return free(b), printf("  read: %s\n", nt_data_error()), *bad = 1;
    int e = 0;
    for (int64_t i = 0; i < n; i++) {
        const int64_t z = c[0] + i / (c[4] * c[5]), y = c[1] + i / c[5] % c[4], x = c[2] + i % c[5];
        int want = z < 0 || y < 0 || x < 0 || z >= SZ || y >= SY || x >= SX ? 0 : val((int)z, (int)y, (int)x);
        if (want && ((z / CZ == 1 && y / CY == 1 && x / CX == 1) || (z / SHZ == 1 && y / SHY == 1 && x / SHX == 1))) want = 7;
        if (b[i] != want && e++ < 3) printf("  got %d want %d at (%lld,%lld,%lld)\n", b[i], want, (long long)z, (long long)y, (long long)x);
    }
    free(b);
    return *bad |= e;
}

static int test_zarr_shard(void)
{
    char root[] = "/tmp/nwc-zarr-XXXXXX";
    if (!mkdtemp(root)) return 1;
    snprintf(dirs[ndirs++], 300, "%s", root);
    int bad = 0;
    struct { int codec, crc, start; } cfg[] = {{RAW, 0, 0}, {ZSTD, 1, 0}, {BLOSC, 0, 1}, {ZLIB, 1, 1}};
    const int64_t crops[][6] = {{0, 0, 0, SZ, SY, SX}, {3, 4, 5, 5, 6, 7}, {-2, -3, -1, 6, 7, 5}, {6, 9, 10, 6, 6, 9}, {4, 5, 6, 4, 5, 6}, {9, 12, 16, 1, 1, 1}};
    for (int k = 0; k < 4; k++) {
        char d[400];
        snprintf(d, sizeof d, "%s/s%d", root, k);
        make_sharded(d, cfg[k].codec, cfg[k].crc, cfg[k].start);
        nt_arr *a = nt_arr_open(d);
        if (!a) {
            printf("  open %d: %s\n", k, nt_data_error());
            bad = 1;
            continue;
        }
        int64_t ch[3];
        nt_arr_chunks(a, ch);
        bad |= ch[0] != CZ || ch[1] != CY || ch[2] != CX;
        for (int pass = 0; pass < 2; pass++) {   /* cold, then from the cache; then with no cache */
            for (int i = 0; i < 6; i++) check_sharded(a, crops[i], &bad);
            if (pass) nt_arr_cache(a, 0);
        }
        for (int i = 0; i < 6; i++) check_sharded(a, crops[i], &bad);
        nt_arr_close(a);
    }
    /* a corrupt shard index (crc32c) is an error, not fill */
    char p[420];
    snprintf(p, sizeof p, "%s/s0/c/0/0/0", root);
    FILE *f = fopen(p, "r+b");
    if (f) fseek(f, -6, SEEK_END), fputc(0x5a, f), fclose(f);
    snprintf(p, sizeof p, "%s/s0", root);
    nt_arr *a = nt_arr_open(p);
    uint16_t one;
    bad |= !a || nt_arr_read(a, (int64_t[]){0, 0, 0, 1, 1, 1}, NT_D_U16, &one) == 0;
    nt_arr_close(a);
    printf("  sharded: raw, zstd + crc32c, blosc (index at the start), gzip + crc32c (start): %s\n", bad ? "FAIL" : "ok");
    cleanup();
    return bad;
}
NWC_TEST_F(zarr_shard, NWC_T_QUICK);

/* ---- sharded volcomp, as the scroll volumes are stored: u8, 128^3 chunks, shards of 128 x 256 x 256 ---- */
static void make_volcomp(const char *dir, const int S[3], float q, uint8_t (*fv)(int, int, int))
{
    mk(dir);
    char meta[1600], p[420];
    snprintf(meta, sizeof meta,
             "{\"zarr_format\":3,\"node_type\":\"array\",\"shape\":[%d,%d,%d],\"data_type\":\"uint8\",\"chunk_grid\":{\"name\":\"regular\","
             "\"configuration\":{\"chunk_shape\":[128,256,256]}},\"chunk_key_encoding\":{\"name\":\"default\",\"configuration\":{\"separator\":\"/\"}},"
             "\"fill_value\":0,\"codecs\":[{\"name\":\"sharding_indexed\",\"configuration\":{\"chunk_shape\":[128,128,128],\"codecs\":[{\"name\":"
             "\"volcomp\",\"configuration\":{\"q\":%g}}],\"index_codecs\":[{\"name\":\"bytes\",\"configuration\":{\"endian\":\"little\"}},"
             "{\"name\":\"crc32c\"}],\"index_location\":\"end\"}}],\"dimension_names\":[\"z\",\"y\",\"x\"]}",
             S[0], S[1], S[2], q);
    snprintf(p, sizeof p, "%s/zarr.json", dir), put(p, meta, strlen(meta));
    snprintf(p, sizeof p, "%s/c", dir), mk(p);
    uint8_t *ch = malloc(VOLCOMP_CHUNK_VOXELS);
    for (int sz = 0; sz * 128 < S[0]; sz++)
        for (int sy = 0; sy * 256 < S[1]; sy++)
            for (int sx = 0; sx * 256 < S[2]; sx++) {
                void *encs[4] = {0};
                size_t len[4];
                for (int i = 0; i < 4; i++) {
                    const int y0 = sy * 256 + i / 2 * 128, x0 = sx * 256 + i % 2 * 128;
                    if (y0 >= S[1] || x0 >= S[2]) continue;
                    int any = 0;
                    for (int z = 0; z < 128; z++)
                        for (int y = 0; y < 128; y++)
                            for (int x = 0; x < 128; x++) {
                                const int Z = sz * 128 + z, Y = y0 + y, X = x0 + x;
                                any |= ch[(z * 128 + y) * 128 + x] = Z < S[0] && Y < S[1] && X < S[2] ? fv(Z, Y, X) : 0;
                            }
                    if (!any) continue;   /* (all air: absent, as the scroll volumes leave it) */
                    encs[i] = malloc(VOLCOMP_ENCODE_BOUND);
                    if (volcomp_encode(ch, q, encs[i], VOLCOMP_ENCODE_BOUND, &len[i]) != VOLCOMP_OK) printf("  volcomp_encode failed\n");
                }
                snprintf(p, sizeof p, "%s/c/%d", dir, sz), mk(p);
                snprintf(p, sizeof p, "%s/c/%d/%d", dir, sz, sy), mk(p);
                snprintf(p, sizeof p, "%s/c/%d/%d/%d", dir, sz, sy, sx);
                put_shard(p, 4, encs, len, 0);
                for (int i = 0; i < 4; i++) free(encs[i]);
            }
    free(ch);
}
static uint8_t vc_ramp(int z, int y, int x) { return (uint8_t)((z * 7 + y * 3 + x) % 251 + 1); }
static uint8_t vc_blob(int z, int y, int x)   /* a ball of "papyrus" in air */
{
    const double d = (z - 70.0) * (z - 70.0) + (y - 150.0) * (y - 150.0) + (x - 60.0) * (x - 60.0);
    return d < 40.0 * 40.0 ? (uint8_t)(40 + (z * 13 + y * 7 + x * 3) % 200) : 0;
}
static uint8_t vc_blob_mask(int z, int y, int x)   /* the ball at 1/16, as a pyramid level would hold it */
{
    for (int dz = 0; dz < 16; dz += 3)
        for (int dy = 0; dy < 16; dy += 3)
            for (int dx = 0; dx < 16; dx += 3)
                if (vc_blob(z * 16 + dz, y * 16 + dy, x * 16 + dx)) return 1;
    return 0;
}

/* lossless volcomp reads back exactly; a tiny conv net over a sharded volcomp volume (zarr in) against the same volume from host
   memory, dense and with a sharded mask (empty tiles unread, batches of 2): equal where the mask is non-zero */
static nt w1, w2;
static nt vnet(void *ctx, nt x)
{
    (void)ctx;
    const int p[3] = {1, 1, 1};
    nt h = nt_relu(nt_adds(nt_conv(nt_muls(x, 1.0 / 255), w1, nullptr, p, nullptr, 1), 0.1));
    return nt_conv(h, w2, nullptr, p, nullptr, 1);
}
static int test_zarr_volcomp(void)
{
    if (nwc_backend() == BK_REF) return NWC_SKIP;
    char root[] = "/tmp/nwc-zarr-XXXXXX";
    if (!mkdtemp(root)) return 1;
    snprintf(dirs[ndirs++], 300, "%s", root);
    int bad = 0;
    char d[400], dm[400];
    const int S[3] = {150, 300, 140};
    snprintf(d, sizeof d, "%s/ramp", root);
    make_volcomp(d, S, VOLCOMP_Q_LOSSLESS, vc_ramp);
    nt_arr *a = nt_arr_open(d);
    if (!a) return printf("  open: %s\n", nt_data_error()), cleanup(), 1;
    const int64_t c[6] = {100, 90, 3, 50, 200, 137};
    uint8_t *b = malloc(50 * 200 * 137);
    bad |= nt_arr_read(a, c, NT_D_U8, b) != 0;
    int64_t e = 0;
    for (int64_t i = 0; i < 50 * 200 * 137; i++) e += b[i] != vc_ramp((int)(100 + i / (200 * 137)), (int)(90 + i / 137 % 200), (int)(3 + i % 137));
    printf("  volcomp lossless, sharded: %lld voxels differ\n", (long long)e);
    bad |= e != 0;
    free(b), nt_arr_close(a);
    /* inference: lossy (q 8) data, the ball */
    snprintf(d, sizeof d, "%s/ball", root), snprintf(dm, sizeof dm, "%s/ball16", root);
    make_volcomp(d, S, 8.0f, vc_blob);
    {   /* the mask: a v3 sharded raw array at 1/16 (one shard, one chunk) */
        const int M[3] = {(S[0] + 15) / 16, (S[1] + 15) / 16, (S[2] + 15) / 16};
        char meta[1200], p[420];
        mk(dm);
        snprintf(meta, sizeof meta,
                 "{\"zarr_format\":3,\"node_type\":\"array\",\"shape\":[%d,%d,%d],\"data_type\":\"uint8\",\"chunk_grid\":{\"name\":\"regular\","
                 "\"configuration\":{\"chunk_shape\":[16,32,16]}},\"chunk_key_encoding\":{\"name\":\"default\",\"configuration\":{\"separator\":\"/\"}},"
                 "\"fill_value\":0,\"codecs\":[{\"name\":\"sharding_indexed\",\"configuration\":{\"chunk_shape\":[16,32,16],\"codecs\":[{\"name\":\"bytes\"},"
                 "{\"name\":\"zstd\",\"configuration\":{\"level\":3}}],\"index_codecs\":[{\"name\":\"bytes\",\"configuration\":{\"endian\":\"little\"}},"
                 "{\"name\":\"crc32c\"}],\"index_location\":\"end\"}}]}",
                 M[0], M[1], M[2]);
        snprintf(p, sizeof p, "%s/zarr.json", dm), put(p, meta, strlen(meta));
        uint8_t m[16 * 32 * 16] = {0};
        for (int z = 0; z < M[0]; z++)
            for (int y = 0; y < M[1]; y++)
                for (int x = 0; x < M[2]; x++) m[(z * 32 + y) * 16 + x] = vc_blob_mask(z, y, x);
        size_t n;
        void *en = enc(ZSTD, m, sizeof m, 1, &n);
        snprintf(p, sizeof p, "%s/c", dm), mk(p), snprintf(p, sizeof p, "%s/c/0", dm), mk(p), snprintf(p, sizeof p, "%s/c/0/0", dm), mk(p);
        snprintf(p, sizeof p, "%s/c/0/0/0", dm), put_shard(p, 1, &en, &n, 0);
        free(en);
    }
    a = nt_arr_open(d);
    if (!a) return printf("  open: %s\n", nt_data_error()), cleanup(), 1;
    w1 = nt_param("vsh_w1", 5, (int64_t[]){4, 1, 3, 3, 3}), w2 = nt_param("vsh_w2", 5, (int64_t[]){1, 4, 3, 3, 3});
    nt_init_he(w1, 27, 1), nt_init_he(w2, 108, 2);
    const int64_t V = (int64_t)S[0] * S[1] * S[2];
    float *host = malloc(V * sizeof *host), *ref = malloc(V * sizeof *ref), *got = malloc(V * sizeof *got), *wref = malloc(V * sizeof *wref);
    bad |= nt_arr_read(a, (int64_t[]){0, 0, 0, S[0], S[1], S[2]}, NT_D_F32, host) != 0;
    nt_vol_opts h = {.cin = 1, .src = host, .shape = {S[0], S[1], S[2]}, .dst = ref, .tile = {64, 64, 64}};
    bad |= nt_infer_volume(vnet, nullptr, &h) != 0;
    {   /* the same volume as u8 (src_u8: uploaded as bytes, widened on the device): the f32 run's outputs */
        uint8_t *h8 = malloc((size_t)V);
        bad |= nt_arr_read(a, (int64_t[]){0, 0, 0, S[0], S[1], S[2]}, NT_D_U8, h8) != 0;
        nt_vol_opts u = {.cin = 1, .src_u8 = h8, .shape = {S[0], S[1], S[2]}, .dst = got, .tile = {64, 64, 64}, .skip_below = 1, .below = -1};
        bad |= nt_infer_volume(vnet, nullptr, &u) != 0;
        double md = 0;
        for (int64_t i = 0; i < V; i++) md = fmax(md, fabs(got[i] - ref[i]));
        printf("  u8 host input: %lld tiles run, max diff from f32's %.1e\n", (long long)u.tiles_run, md);
        bad |= md != 0 || u.tiles_run != u.ntiles;
        /* dst_u8: the output's bytes made on the device, against the host rule on the f32 run's outputs (skipped tiles: the input) */
        float lo = got[0], hi = got[0];
        for (int64_t i = 0; i < V; i++) lo = fminf(lo, got[i]), hi = fmaxf(hi, got[i]);
        const float k = (hi - lo) / 255;
        nt_vol_opts f = {.cin = 1, .src_u8 = h8, .shape = {S[0], S[1], S[2]}, .dst = got, .tile = {64, 64, 64}, .skip_below = 1, .below = 0};
        bad |= nt_infer_volume(vnet, nullptr, &f) != 0;
        uint8_t *g8 = malloc((size_t)V);
        nt_vol_opts q = {.cin = 1, .src_u8 = h8, .shape = {S[0], S[1], S[2]}, .dst_u8 = g8, .u8_lo = lo, .u8_k = k, .tile = {64, 64, 64}, .skip_below = 1, .below = 0};
        bad |= nt_infer_volume(vnet, nullptr, &q) != 0;
        int64_t nd = 0, nz = 0;
        for (int64_t i = 0; i < V; i++) {
            const float y = got[i], t = (y - lo) / k + 0.5f;
            const uint8_t e = y == 0.0f ? h8[i] : (uint8_t)(t < 0 ? 0 : t > 255 ? 255 : t);
            nd += g8[i] != e, nz += y == 0.0f;
        }
        printf("  u8 output (%lld of %lld tiles run, %lld outputs 0): %lld bytes differ from the host rule\n", (long long)q.tiles_run, (long long)q.ntiles,
               (long long)nz, (long long)nd);
        bad |= nd != 0 || !q.stored || q.tiles_run == q.ntiles;
        free(g8);
        free(h8);
    }
    /* 0 dense, 1 masked (batches of 2), against the host run; 2 window mode (halo 8, gaussian blend: the weighted path), dense,
       3 the same masked, against 2 */
    for (int r = 0; r < 4; r++) {
        nt_vol_opts o = {.cin = 1, .arr = &a, .dst = r == 2 ? wref : got, .tile = {64, 64, 64}};
        if (r & 1) o.mask_zarr = dm, o.empty = NT_EMPTY_NET, o.batch = r == 1 ? 2 : 1;
        if (r >= 2) o.halo = 8, o.period = 8, o.blend = NT_BLEND_GAUSS;
        bad |= nt_infer_volume(vnet, nullptr, &o) != 0;
        if (r == 2) continue;
        double md = 0;
        int64_t nb = 0;
        for (int64_t i = 0; i < V; i++) {
            const int64_t z = i / ((int64_t)S[1] * S[2]), y = i / S[2] % S[1], x = i % S[2];
            if (r && !vc_blob_mask((int)(z / 16), (int)(y / 16), (int)(x / 16))) continue;
            md = fmax(md, fabs(got[i] - (r == 3 ? wref : ref)[i])), nb++;
        }
        printf("  volcomp q8, sharded, zarr in%s: %lld of %lld tiles run, %lld voxels compared: max diff %.1e\n",
               r == 1 ? ", sharded mask, batches of 2" : r == 3 ? ", windows + gaussian, sharded mask" : "", (long long)o.tiles_run, (long long)o.ntiles,
               (long long)nb, md);
        bad |= md != 0 || (r && o.tiles_run >= o.ntiles) || o.stored != (r < 2);
    }
    free(host), free(ref), free(got), free(wref), nt_arr_close(a);
    nt_free_all();
    cleanup();
    return bad;
}
NWC_TEST_F(zarr_volcomp, NWC_T_QUICK);

/* volcomp deblocking on read (mega 12-19): a smooth "papyrus" field with air at q 16 - the deblocked read is closer to the source than
   the plain one, a crop equals the same voxels of a whole read (the grown region gives every crop its context), exact zeros stay 0,
   NT_VC_DEBLOCK=0 gives the plain decode, and a lossless array reads back exactly either way */
static uint8_t vc_smooth(int z, int y, int x)
{
    if (x < 20) return 0;   /* (masked air: a real edge) */
    return (uint8_t)(110 + 50 * sin(z * 0.07) * cos(y * 0.05) + 30 * sin(x * 0.11 + z * 0.03));
}
static int test_zarr_volcomp_deblock(void)
{
    char root[] = "/tmp/nwc-zarr-XXXXXX";
    if (!mkdtemp(root)) return 1;
    snprintf(dirs[ndirs++], 300, "%s", root);
    int bad = 0;
    char d[400];
    const int S[3] = {161, 305, 145};   /* (a block of one voxel at each end, as PHercParis3's 68417 planes: its face has no second voxel to look at) */
    snprintf(d, sizeof d, "%s/smooth", root);
    make_volcomp(d, S, 16.0f, vc_smooth);
    const int64_t V = (int64_t)S[0] * S[1] * S[2];
    uint8_t *on = malloc((size_t)V), *off = malloc((size_t)V);
    setenv("NT_VC_DEBLOCK", "0", 1);
    nt_arr *a = nt_arr_open(d);
    bad |= !a || nt_arr_read(a, (int64_t[]){0, 0, 0, S[0], S[1], S[2]}, NT_D_U8, off) != 0;
    nt_arr_close(a);
    unsetenv("NT_VC_DEBLOCK");
    a = nt_arr_open(d);
    bad |= !a || nt_arr_read(a, (int64_t[]){0, 0, 0, S[0], S[1], S[2]}, NT_D_U8, on) != 0;
    double e0 = 0, e1 = 0;
    int64_t z0 = 0, nd = 0;
    for (int64_t i = 0; i < V; i++) {
        const int z = (int)(i / ((int64_t)S[1] * S[2])), y = (int)(i / S[2] % S[1]), x = (int)(i % S[2]);
        const double s = vc_smooth(z, y, x);
        e0 += (off[i] - s) * (off[i] - s), e1 += (on[i] - s) * (on[i] - s);
        z0 += off[i] == 0 && on[i] != off[i], nd += on[i] != off[i];   /* (the guard: a decoded exact 0 is never changed) */
    }
    const double p0 = 10 * log10(255.0 * 255 * V / fmax(e0, 1)), p1 = 10 * log10(255.0 * 255 * V / fmax(e1, 1));
    /* a crop not on the block grid, read alone (f32), against the whole read */
    const int64_t c[6] = {100, 228, 45, 61, 77, 100};
    float *cb = malloc(sizeof *cb * (size_t)(c[3] * c[4] * c[5]));
    bad |= nt_arr_read(a, c, NT_D_F32, cb) != 0;
    int64_t cd = 0;
    for (int64_t z = 0; z < c[3]; z++)
        for (int64_t y = 0; y < c[4]; y++)
            for (int64_t x = 0; x < c[5]; x++) cd += cb[(z * c[4] + y) * c[5] + x] != on[((c[0] + z) * S[1] + c[1] + y) * S[2] + c[2] + x];
    printf("  volcomp q16 deblock: PSNR %.2f -> %.2f dB, %lld voxels changed, %lld of them decoded zeros; a crop vs the whole read: %lld differ\n", p0, p1,
           (long long)nd, (long long)z0, (long long)cd);
    bad |= !(p1 > p0) || nd == 0 || z0 != 0 || cd != 0;
    free(cb), nt_arr_close(a);
    /* lossless: exact with the deblock on */
    snprintf(d, sizeof d, "%s/ramp", root);
    make_volcomp(d, S, VOLCOMP_Q_LOSSLESS, vc_ramp);
    a = nt_arr_open(d);
    bad |= !a || nt_arr_read(a, (int64_t[]){0, 0, 0, S[0], S[1], S[2]}, NT_D_U8, on) != 0;
    int64_t le = 0;
    for (int64_t i = 0; i < V; i++) le += on[i] != vc_ramp((int)(i / ((int64_t)S[1] * S[2])), (int)(i / S[2] % S[1]), (int)(i % S[2]));
    printf("  lossless with the deblock on: %lld voxels differ\n", (long long)le);
    bad |= le != 0;
    nt_arr_close(a), free(on), free(off);
    cleanup();
    return bad;
}
NWC_TEST_F(zarr_volcomp_deblock, NWC_T_QUICK);

/* a box larger than the chunk cache, unpacked a layer of chunks at a time (lib/data.c vc_box), against the same box through the cache: the same bytes, at steps without and with the
   deblocking, of a lossless array (other chunks than the lossy ones), with chunks that are not there, on and off the block grid, at the array's ends and past them, u8 and f32 */
static uint8_t vc_rough(int z, int y, int x)
{
    if (x < 20 || (z < 128 && y >= 128 && y < 256 && x >= 128)) return 0;
    return (uint8_t)(110 + 50 * sin(z * 0.07) * cos(y * 0.05) + 30 * sin(x * 0.11 + z * 0.03) + (z * 7919 ^ y * 104729 ^ x * 1299709) % 13);
}
static int test_zarr_volcomp_box(void)
{
    char root[] = "/tmp/nwc-zarr-XXXXXX";
    if (!mkdtemp(root)) return 1;
    snprintf(dirs[ndirs++], 300, "%s", root);
    int bad = 0;
    const int64_t N = 310;
    float *u = malloc(sizeof *u * (size_t)(N * N * N)), *v = malloc(sizeof *v * (size_t)(N * N * N));
    for (int t = 0; t < 4; t++) {
        const float q = (float[]){VOLCOMP_Q_LOSSLESS, 2, 8, 24}[t];
        const int S[3] = {t % 2 ? 300 : 289, t % 2 ? 290 : 305, t % 2 ? 278 : 273};   /* (whole blocks and a part; or one voxel more than whole blocks) */
        char d[400];
        snprintf(d, sizeof d, "%s/q%g", root, q), make_volcomp(d, S, q, vc_rough);
        nt_arr *a = nt_arr_open(d), *b = nt_arr_open(d);
        if (!a || !b) return 1;
        nt_arr_cache(a, 0), nt_arr_cache(b, 1ll << 30);
        bad |= nt_arr_read(a, (int64_t[]){0, 0, 0, 1, 1, 1}, NT_D_U8, u);   /* (the first read tells the step) */
        int64_t diff = 0, vox = 0;
        uint64_t h = 7;
        for (int k = 0; k < 8; k++) {
            int64_t c[6];
            for (int i = 0; i < 3; i++) {   /* the whole; blocks; anywhere, past the ends too */
                h = h * 6364136223846793005ull + 1442695040888963407ull;
                const int64_t r = (int64_t)(h >> 33);
                c[i] = k == 0 ? 0 : k < 4 ? r % 7 * 16 : r % 100 - 15, h = h * 6364136223846793005ull + 1442695040888963407ull;
                c[3 + i] = k == 0 ? S[i] : k < 4 ? 160 : 140 + (int64_t)(h >> 33) % 160;
            }
            const nt_dtype_host as = k % 3 == 2 ? NT_D_F32 : NT_D_U8;
            const int64_t n = c[3] * c[4] * c[5];
            memset(u, 1, (size_t)n * 4), memset(v, 1, (size_t)n * 4);
            bad |= nt_arr_read(a, c, as, u) || nt_arr_read(b, c, as, v);
            for (int64_t i = 0; i < n; i++) diff += as == NT_D_F32 ? u[i] != v[i] : ((uint8_t *)u)[i] != ((uint8_t *)v)[i];
            diff += memcmp((uint8_t *)u + n * (as == NT_D_F32 ? 4 : 1), (uint8_t *)v + n * (as == NT_D_F32 ? 4 : 1), as == NT_D_F32 ? 0 : (size_t)n) != 0;   /* (nothing past the box) */
            vox += n;
        }
        printf("  volcomp q%g, boxes past the cache: %lld of %lld voxels differ\n", q, (long long)diff, (long long)vox);
        bad |= diff != 0;
        nt_arr_close(a), nt_arr_close(b);
    }
    free(u), free(v), cleanup();
    return bad;
}
NWC_TEST_F(zarr_volcomp_box, NWC_T_QUICK);

/* a dense winding volume's two arrays, one shard each: windings (int32, volcomp's mode "predict") and kinds (u8, mode "labels", 5 where a chunk is absent) come back exactly, through the chunk
   cache and past it, on and off the chunk grid */
static int32_t vm_wind(int z, int y, int x) { return (int32_t)(256 * (sqrt((y - 90.0) * (y - 90.0) + (x - 40.0 - z * 0.1) * (x - 40.0 - z * 0.1)) / 7) + 3 * sin(z * 0.2)) - 900; }
static uint8_t vm_kind(int z, int y, int x) { return y >= 128 && x >= 128 ? 5 : (uint8_t)((vm_wind(z, y, x) >> 5 & 3) | (x * 31 + y * 17 + z) % 97 / 96 << 6); }
static int test_zarr_volcomp_modes(void)
{
    char root[] = "/tmp/nwc-zarr-XXXXXX", d[400], p[420], meta[1600];
    if (!mkdtemp(root)) return 1;
    snprintf(dirs[ndirs++], 300, "%s", root);
    enum { NZ = 128, NY = 200, NX = 256 };
    int bad = 0;
    int32_t *w = malloc(sizeof *w * NZ * NY * NX), *ch = malloc(sizeof *ch * VOLCOMP_CHUNK_VOXELS);
    uint8_t *kc = malloc(VOLCOMP_CHUNK_VOXELS);
    for (int a = 0; a < 2; a++) {
        snprintf(d, sizeof d, "%s/%s", root, a ? "kinds" : "winding"), mk(d);
        snprintf(meta, sizeof meta,
                 "{\"zarr_format\":3,\"node_type\":\"array\",\"shape\":[%d,%d,%d],\"data_type\":\"%s\",\"chunk_grid\":{\"name\":\"regular\","
                 "\"configuration\":{\"chunk_shape\":[128,256,256]}},\"chunk_key_encoding\":{\"name\":\"default\",\"configuration\":{\"separator\":\"/\"}},"
                 "\"fill_value\":%d,\"codecs\":[{\"name\":\"sharding_indexed\",\"configuration\":{\"chunk_shape\":[128,128,128],\"codecs\":[{\"name\":"
                 "\"volcomp\",\"configuration\":{\"mode\":\"%s\"}}],\"index_codecs\":[{\"name\":\"bytes\",\"configuration\":{\"endian\":\"little\"}},"
                 "{\"name\":\"crc32c\"}],\"index_location\":\"end\"}}]}",
                 NZ, NY, NX, a ? "uint8" : "int32", a ? 5 : 0, a ? "labels" : "predict");
        snprintf(p, sizeof p, "%s/zarr.json", d), put(p, meta, strlen(meta));
        void *encs[4] = {0};
        size_t len[4];
        for (int i = 0; i < (a ? 3 : 4); i++) {   /* (the kinds' last chunk: absent) */
            for (int j = 0; j < (int)VOLCOMP_CHUNK_VOXELS; j++) {
                const int z = j >> 14, y = i / 2 * 128 + (j >> 7 & 127), x = i % 2 * 128 + (j & 127);
                ch[j] = vm_wind(z, y, x), kc[j] = vm_kind(z, y, x);
            }
            encs[i] = malloc(VOLCOMP_TYPED_ENCODE_BOUND);
            const volcomp_status s = a ? volcomp_labels_encode(kc, encs[i], VOLCOMP_TYPED_ENCODE_BOUND, &len[i])
                                       : volcomp_encode_typed_pred(ch, VOLCOMP_DTYPE_I32, 0, encs[i], VOLCOMP_TYPED_ENCODE_BOUND, &len[i]);
            if (s != VOLCOMP_OK) bad = 1, printf("  encode failed\n");
        }
        for (const char *q = "/c\0/c/0\0/c/0/0\0"; *q; q += strlen(q) + 1) snprintf(p, sizeof p, "%s%s", d, q), mk(p);
        snprintf(p, sizeof p, "%s/c/0/0/0", d), put_shard(p, 4, encs, len, 0);
        for (int i = 0; i < 4; i++) free(encs[i]);
        for (int cached = 0; cached < 2; cached++) {
            nt_arr *r = nt_arr_open(d);
            if (!r) return printf("  open: %s\n", nt_data_error()), cleanup(), 1;
            nt_arr_cache(r, cached ? 1ll << 30 : 0);
            int64_t diff = 0;
            const int64_t box[2][6] = {{0, 0, 0, NZ, NY, NX}, {17, 60, 101, 90, 131, 150}};
            for (int k = 0; k < 2; k++) {
                const int64_t *c = box[k];
                if (nt_arr_read(r, c, a ? NT_D_U8 : NT_D_F32, w)) bad = 1, printf("  read: %s\n", nt_data_error());
                for (int64_t i = 0; i < c[3] * c[4] * c[5]; i++) {
                    const int z = (int)(c[0] + i / (c[4] * c[5])), y = (int)(c[1] + i / c[5] % c[4]), x = (int)(c[2] + i % c[5]);
                    diff += a ? ((uint8_t *)w)[i] != vm_kind(z, y, x) : ((float *)w)[i] != (float)vm_wind(z, y, x);
                }
            }
            printf("  %s, %s the cache: %lld cells differ\n", a ? "kinds" : "windings", cached ? "through" : "past", (long long)diff);
            bad |= diff != 0, nt_arr_close(r);
        }
    }
    free(w), free(ch), free(kc), cleanup();
    return bad;
}
NWC_TEST_F(zarr_volcomp_modes, NWC_T_QUICK);

/* vc-delta3d (third_party/vc_delta3d): three real chunks of a rank-4 [6, z, y, x] u8 fibre-prediction zarr (lib/testdata, see its
   README), each channel read through nt_arr_open_channel against the FNV-1a 64 of the Python decoder's output (vc-delta3d 0.3.2,
   numcodecs Delta3D(channel_axis="first")): byte for byte. Then a rank-3 u8 array encoded by the vendored encoder, read back. */
static const uint8_t vcd_c0[] = {
#embed "testdata/vcd3d_l4_21_3_10.bin"
};
static const uint8_t vcd_c1[] = {
#embed "testdata/vcd3d_l4_21_12_6.bin"
};
static const uint8_t vcd_c2[] = {
#embed "testdata/vcd3d_l4_21_12_7.bin"
};
static uint64_t fnv1a(const uint8_t *p, size_t n)
{
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 0x100000001b3ull;
    return h;
}
static int test_zarr_vcd3d(void)
{
    char root[] = "/tmp/nwc-zarr-XXXXXX";
    if (!mkdtemp(root)) return 1;
    snprintf(dirs[ndirs++], 300, "%s", root);
    int bad = 0;
    static const uint64_t want[3][6] = {
        {0xded3b02c9516f8aeull, 0x0c4723a21d9dd941ull, 0x405237eca0cdf226ull, 0xba323345a1f48a76ull, 0x5aceaf78ed57a090ull, 0xcd26bb5846f9894dull},
        {0x8e681ed6b4b15baeull, 0x1d6f1961e5d68d17ull, 0x42da7df78d6a50bdull, 0x3fc723944b5eca9aull, 0x820a59478565b4e0ull, 0xd246ca06fdf932fbull},
        {0xe54af3f8c97d5839ull, 0x7cfe4b71c4fcf1e5ull, 0x4682e1f53dc3f175ull, 0x8e69e6bd936674a1ull, 0x18c9453d4884a74bull, 0xbc53cd95e7fe5e2bull}};
    const uint8_t *chunk[3] = {vcd_c0, vcd_c1, vcd_c2};
    const size_t clen[3] = {sizeof vcd_c0, sizeof vcd_c1, sizeof vcd_c2};
    /* one rank-4 array of 3 chunks along x: [6, 64, 64, 192], chunks [6, 64, 64, 64], "/" keys (0/0/0/k) */
    char d[400], p[460];
    snprintf(d, sizeof d, "%s/fib", root), mk(d);
    const char *meta = "{\"zarr_format\":2,\"shape\":[6,64,64,192],\"chunks\":[6,64,64,64],\"dtype\":\"|u1\",\"compressor\":{\"id\":\"vc-delta3d\",\"quant\":1,"
                       "\"channel_axis\":\"first\"},\"fill_value\":0,\"order\":\"C\",\"filters\":null,\"dimension_separator\":\"/\"}";
    snprintf(p, sizeof p, "%s/.zarray", d), put(p, meta, strlen(meta));
    snprintf(p, sizeof p, "%s/0", d), mk(p), snprintf(p, sizeof p, "%s/0/0", d), mk(p), snprintf(p, sizeof p, "%s/0/0/0", d), mk(p);
    for (int k = 0; k < 3; k++) snprintf(p, sizeof p, "%s/0/0/0/%d", d, k), put(p, chunk[k], clen[k]);
    bad |= nt_arr_open(d) != nullptr;   /* rank 4 needs a channel */
    uint8_t *b = malloc(64 * 64 * 192), *c = malloc(64 * 64 * 64);
    int ok = 0;
    for (int ch = 0; ch < 6; ch++) {
        nt_arr *a = nt_arr_open_channel(d, ch);
        if (!a) {
            printf("  vc-delta3d open channel %d: %s\n", ch, nt_data_error());
            bad = 1;
            continue;
        }
        int64_t s[3];
        nt_arr_shape(a, s);
        bad |= s[0] != 64 || s[1] != 64 || s[2] != 192;
        if (nt_arr_read(a, (int64_t[]){0, 0, 0, 64, 64, 192}, NT_D_U8, b)) {
            printf("  vc-delta3d read channel %d: %s\n", ch, nt_data_error());
            bad = 1;
        } else
            for (int k = 0; k < 3; k++) {
                for (int i = 0; i < 64 * 64; i++) memcpy(c + (size_t)i * 64, b + (size_t)i * 192 + (size_t)k * 64, 64);
                ok += fnv1a(c, 64 * 64 * 64) == want[k][ch];
            }
        nt_arr_close(a);
    }
    bad |= nt_arr_open_channel(d, 6) != nullptr;
    printf("  vc-delta3d: %d of 18 real chunk channels byte-exact with the Python decoder\n", ok);
    bad |= ok != 18;
    free(b), free(c);
    /* rank 3: a 40 x 50 x 70 u8 ramp in [32, 32, 32] chunks, encoded here (default options), read back */
    {
        enum { Z = 40, Y = 50, X = 70, C = 32 };
        vc_encode_options opt = vc_default_options();
        opt.shape[0] = opt.shape[1] = opt.shape[2] = C;
        snprintf(d, sizeof d, "%s/ramp", root), mk(d);
        char m[400];
        snprintf(m, sizeof m, "{\"zarr_format\":2,\"shape\":[%d,%d,%d],\"chunks\":[%d,%d,%d],\"dtype\":\"|u1\",\"compressor\":{\"id\":\"vc-delta3d\",\"quant\":1},"
                 "\"fill_value\":0,\"order\":\"C\",\"filters\":null}", Z, Y, X, C, C, C);
        snprintf(p, sizeof p, "%s/.zarray", d), put(p, m, strlen(m));
        uint8_t *src = malloc(C * C * C);
        for (int cz = 0; cz < 2; cz++)
            for (int cy = 0; cy < 2; cy++)
                for (int cx = 0; cx < 3; cx++) {
                    for (int i = 0; i < C * C * C; i++) {
                        const int z = cz * C + i / (C * C), y = cy * C + i / C % C, x = cx * C + i % C;
                        src[i] = (uint8_t)(z * 3 + y * 5 + x * 7 + (x * y) % 11);
                    }
                    uint8_t *e = nullptr;
                    size_t n = 0;
                    if (!vc_compress(src, C * C * C, &opt, &e, &n)) {
                        bad = 1;
                        continue;
                    }
                    snprintf(p, sizeof p, "%s/%d.%d.%d", d, cz, cy, cx), put(p, e, n), vc_free(e);
                }
        free(src);
        nt_arr *a = nt_arr_open(d);
        uint8_t *r = malloc(Z * Y * X);
        int64_t e = -1;
        if (a && !nt_arr_read(a, (int64_t[]){0, 0, 0, Z, Y, X}, NT_D_U8, r)) {
            e = 0;
            for (int i = 0; i < Z * Y * X; i++) {
                const int z = i / (Y * X), y = i / X % Y, x = i % X;
                e += r[i] != (uint8_t)(z * 3 + y * 5 + x * 7 + (x * y) % 11);
            }
        } else printf("  vc-delta3d rank 3: %s\n", nt_data_error());
        printf("  vc-delta3d rank 3, encoded here: %lld voxels differ\n", (long long)e);
        bad |= e != 0;
        free(r), nt_arr_close(a);
    }
    /* rank 4, a chunk a channel: [11, 5, 6, 9] in [1, 4, 4, 4] chunks, raw; channel 10's keys have two digits, one chunk is absent */
    {
        enum { Z = 5, Y = 6, X = 9 };
        snprintf(d, sizeof d, "%s/sep", root), mk(d);
        const char *m = "{\"zarr_format\":2,\"shape\":[11,5,6,9],\"chunks\":[1,4,4,4],\"dtype\":\"|u1\",\"compressor\":null,\"fill_value\":7,\"order\":\"C\",\"filters\":null}";
        snprintf(p, sizeof p, "%s/.zarray", d), put(p, m, strlen(m));
        uint8_t s4[64], r[Z * Y * X];
        for (int ch = 0; ch < 11; ch++)
            for (int k = 0; k < 2 * 2 * 3; k++) {
                if (ch == 10 && k == 11) continue;
                for (int i = 0; i < 64; i++) s4[i] = (uint8_t)(100 * ch + (k / 6 * 4 + i / 16) * 31 + (k / 3 % 2 * 4 + i / 4 % 4) * 5 + k % 3 * 4 + i % 4);
                snprintf(p, sizeof p, "%s/%d.%d.%d.%d", d, ch, k / 6, k / 3 % 2, k % 3), put(p, s4, 64);
            }
        int e = 0;
        for (int ch = 0; ch < 11; ch += 5) {
            nt_arr *a = nt_arr_open_channel(d, ch);
            if (!a || nt_arr_read(a, (int64_t[]){0, 0, 0, Z, Y, X}, NT_D_U8, r)) { printf("  a chunk a channel: %s\n", nt_data_error()), bad = 1, nt_arr_close(a); continue; }
            for (int i = 0; i < Z * Y * X; i++) {
                const int z = i / (Y * X), y = i / X % Y, x = i % X;
                e += r[i] != (ch == 10 && z > 3 && y > 3 && x > 7 ? 7 : (uint8_t)(100 * ch + z * 31 + y * 5 + x));
            }
            nt_arr_close(a);
        }
        printf("  rank 4, a chunk a channel: %d voxels differ\n", e);
        bad |= e != 0 || nt_arr_open(d) != nullptr || nt_arr_open_channel(d, 11) != nullptr;
    }
    cleanup();
    return bad;
}
NWC_TEST_F(zarr_vcd3d, NWC_T_QUICK);
