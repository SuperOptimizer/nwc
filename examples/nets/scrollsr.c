/* scrollsr: 2x CT super-resolution of scroll volumes, a port of Scroll-Super-Resolution's UNet3DRestorer
   (https://github.com/JasonW25/Scroll-Super-Resolution, commit 4c9eaf6, upscaler/model.py; MIT License, Copyright (c) its
   authors: the architecture, the DoG input filter and the Hann-tiled upscale_volume are theirs, and their checkpoints
   (weights/r7_clean, r10_v3_surfanom, r7_lite32, r7_lite16 .pt) load as they are: NET_PT=<file>.pt).
   A z-scored volume [N][1][D][H][W] (D H W multiples of 4) -> [N][1][2D][2H][2W]: the input and its 5-term
   difference-of-Gaussians sharpening (separable blurs, replicate padding) as 2 channels; a 3-level U-Net of ConvBlock3D
   (conv3 GN SiLU conv3 GN SiLU, GN of 8 groups; with res_block a 1^3 skip), 2^3 average pools down, trilinear 2x up and
   concatenation; the head trilinear-upsamples the features ('tri'; 'shuffle': a conv3 to 8x the channels and a voxel shuffle)
   into a ConvBlock3D (up2_skip: with the input upsampled), and adds a 1^3 conv of them to the upsampled input.
   The configuration is the checkpoint's ("config": base_ch, head, res_block, up2_blocks, up2_skip, in_ch / use_dog); without
   NET_PT: SSR_BASE (48), SSR_HEAD (tri). Real: 96^3 tiles, overlap 24.
   sr4 (scale 4: the checkpoint's config "scale", else SSR_SCALE=4): after the up2 stage a second of the same form ("expand4"
   with the shuffle head, "up4"), the base trilinear 4x; mega2's 9 um -> 2.4 um input path (mega docs/plan.md S0).
   Modes besides the harness': train / eval on sr pairs (below, before ssr_main); build/examples/nets/scrollsr upscale IN OUT [tile=96 overlap=24 [z y x d h w]] [--down 2|4] (NET_PT required;
   the output at the scale, --down a divisor of it)
   upscales the zarr array IN (or a box of it) the way upscale_volume does - z-scored by the statistics of its voxels > 0,
   tiles Hann-weighted and summed, the result z-scored and given the input's scale back - into OUT, an f32 zarr v2 array
   (zstd chunks of 128^3), streamed: memory 2 tiles deep at 2x; --down 2 mean-pools it back to the input's grid as it goes (the
   2x volume never stored); --u8: u8 values, rounded and clipped to 0..255. SSR_CMP=<another OUT> prints the difference to it. */
#define NET_NAME "scrollsr"
#define NET_PT_DICT "state_dict"
#define NET_MAIN_EXTRA ssr_main
#include "net.h"
#include "nt_data.h"
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/stat.h>
#include <zstd.h>
#include "volcomp.h"

static struct {
    int init, base, in_ch, shuffle, res, up2_blocks, up2_skip, scale;
} SC;

/* a number or boolean of the JSON object text j (no nesting needed: the config is flat) */
static int jval(const char *j, const char *key, int def)
{
    char k[64];
    snprintf(k, sizeof k, "\"%s\"", key);
    const char *p = j ? strstr(j, k) : nullptr;
    if (!p || !(p = strchr(p + strlen(k), ':'))) return def;
    while (*++p == ' ') {}
    return !strncmp(p, "true", 4) ? 1 : !strncmp(p, "false", 5) ? 0 : *p == '-' || (*p >= '0' && *p <= '9') ? atoi(p) : def;
}
static void ssr_cfg(void)
{
    if (SC.init) return;
    SC.init = 1;
    const char *f = getenv("NET_PT") && *getenv("NET_PT") ? getenv("NET_PT") : getenv("SSR_INIT");   /* (SSR_INIT: train's init, its config too) */
    char *j = f && *f ? nt_pt_json(f, "config") : nullptr;
    if (f && *f && !j) fprintf(stderr, "scrollsr: %s has no config; defaults\n", f);
    SC.base = jval(j, "base_ch", getenv("SSR_BASE") ? atoi(getenv("SSR_BASE")) : 48);
    SC.in_ch = jval(j, "in_ch", jval(j, "use_dog", 1) ? 2 : 1);
    const char *h = j ? strstr(j, "\"head\"") : nullptr;
    SC.shuffle = h ? strstr(h, "\"shuffle\"") == strchr(h + 6, '"') : getenv("SSR_HEAD") && !strcmp(getenv("SSR_HEAD"), "shuffle");
    SC.res = jval(j, "res_block", 0), SC.up2_blocks = jval(j, "up2_blocks", 1), SC.up2_skip = jval(j, "up2_skip", 0);
    SC.scale = getenv("SSR_SCALE") ? atoi(getenv("SSR_SCALE")) : jval(j, "scale", 2);   /* (SSR_SCALE first: sr4 from a 2x checkpoint) */
    if (SC.scale != 2 && SC.scale != 4) fprintf(stderr, "scrollsr: scale %d (2 or 4)\n", SC.scale), exit(2);
    free(j);
}

static net_cfg net_main(void)
{
    ssr_cfg();
    const int64_t P = patch(getenv("NWC_SMOKE") ? 48 : 96);   /* (the gate's smoke: 48^3, whose training fits a 16 GB card) */
    return (net_cfg){5, {1, 1, P, P, P}, 1, "96^3 tiles", 1e-4};
}

/* ---- named parameters (the state dict's) ---- */
static nt npar(const char *pre, const char *what, int rank, const int64_t *sh, int init, double a)
{
    char n[96];
    snprintf(n, sizeof n, "%s.%s", pre, what);
    NP.name = n;
    return par(rank, sh, init, a);
}
static nt nconv(nt x, const char *pre, int64_t co, int k, int b)
{
    const int64_t ci = nt_dim(x, 1);
    nt w = npar(pre, "weight", 5, (int64_t[]){co, ci, k, k, k}, I_HE, (double)(ci * k * k * k));
    const int p = k / 2, s[3] = {1, 1, 1}, pp[3] = {p, p, p};
    nt y = nt_conv(x, w, s, pp, nullptr, 1);
    return b ? nt_add(y, chan(npar(pre, "bias", 1, (int64_t[]){co}, I_ZERO, 0), y)) : y;
}
static nt ngn(nt x, const char *pre)
{
    const int64_t c = nt_dim(x, 1);
    int g = 8 < c ? 8 : (int)c;
    while (c % g) g--;
    nt w = npar(pre, "weight", 1, (int64_t[]){c}, I_ONE, 0), b = npar(pre, "bias", 1, (int64_t[]){c}, I_ZERO, 0);
    return nt_group_norm(x, g, w, b, 1e-5);
}
/* ConvBlock3D: block.0 conv3, block.1 GN, SiLU, block.3 conv3, block.4 GN, SiLU (+ skip) */
static nt cblock(nt x, const char *pre, int64_t co, int res)
{
    char n[64];
    snprintf(n, sizeof n, "%s.block.0", pre);
    nt y = nconv(x, n, co, 3, 1);
    snprintf(n, sizeof n, "%s.block.1", pre);
    y = nt_silu(ngn(y, n));
    snprintf(n, sizeof n, "%s.block.3", pre);
    y = nconv(y, n, co, 3, 1);
    snprintf(n, sizeof n, "%s.block.4", pre);
    y = nt_silu(ngn(y, n));
    if (!res) return y;
    if (nt_dim(x, 1) == co) return nt_add(y, x);
    snprintf(n, sizeof n, "%s.skip", pre);
    return nt_add(y, nconv(x, n, co, 1, 0));
}

/* ---- the DoG input filter (DoGSharpen): 2.981 x - 3.092 G0.6 x + 0.928 G1.2 x + 0.153 G2.5 x + 0.174 G5.0 x, each G a
   separable blur along D, H, W of radius ceil(3.5 sigma), replicate-padded; elementwise (f32 in every precision mode) ---- */
static const double DOG_S[4] = {0.6, 1.2, 2.5, 5.0}, DOG_C[5] = {2.981, -3.092, 0.928, 0.153, 0.174};
static nt blur(nt v, double sigma)
{
    const int r = (int)ceil(3.5 * sigma), K = 2 * r + 1;
    float k[64], sum = 0;
    for (int i = 0; i < K; i++) {   /* (in f32, as torch computes it) */
        const float t = (float)(i - r) / (float)sigma;
        sum += k[i] = expf(-0.5f * t * t);
    }
    for (int ax = 2; ax < 5; ax++) {
        int64_t lo[5] = {0}, hi[5] = {0}, st[5] = {0}, sp[5];
        lo[ax] = hi[ax] = r;
        nt p = nt_pad_mode(v, lo, hi, NT_PAD_BORDER), acc = nullptr;
        for (int d = 0; d < 5; d++) sp[d] = nt_dim(v, d);
        for (int i = 0; i < K; i++) {
            st[ax] = i, sp[ax] = i + nt_dim(v, ax);
            nt term = nt_mul(nt_slice(p, st, sp), nt_const((double)(k[i] / sum)));
            acc = acc ? nt_add(acc, term) : term;
        }
        v = acc;
    }
    return v;
}
static nt dog(nt x)
{
    nt o = nt_mul(x, nt_const(DOG_C[0]));
    for (int i = 0; i < 4; i++) o = nt_add(o, nt_mul(blur(x, DOG_S[i]), nt_const(DOG_C[1 + i])));
    return o;
}

static nt up2(nt x)
{
    return nt_upsample_linear(x, (int64_t[]){2 * nt_dim(x, 2), 2 * nt_dim(x, 3), 2 * nt_dim(x, 4)}, 0);
}
static nt cat2(nt a, nt b) { return nt_concat(2, (nt[]){a, b}, 1); }

static nt net_forward(nt x, int train)
{
    (void)train;
    ssr_cfg();
    const int64_t c = SC.base;
    const int two[3] = {2, 2, 2};
    nt in = SC.in_ch == 2 ? cat2(x, dog(x)) : x;
    nt s1 = cblock(in, "e1", c, SC.res);
    nt s2 = cblock(nt_avg_pool(s1, two, nullptr, nullptr), "e2", 2 * c, SC.res);
    nt b = cblock(nt_avg_pool(s2, two, nullptr, nullptr), "e3", 4 * c, SC.res);
    nt u2 = cblock(cat2(up2(b), s2), "d2", 2 * c, SC.res);
    nt u1 = cblock(cat2(up2(u2), s1), "d1", c, SC.res);
    nt base = SC.scale == 4 ? nt_upsample_linear(x, (int64_t[]){4 * nt_dim(x, 2), 4 * nt_dim(x, 3), 4 * nt_dim(x, 4)}, 0) : up2(x);
    nt e = SC.shuffle ? nt_pixel_shuffle(nconv(u1, "expand", 8 * c, 3, 1), two) : up2(u1);
    if (SC.up2_skip) e = cat2(e, up2(in));
    nt u = cblock(e, "up2", c, SC.res);
    for (int i = 1; i < SC.up2_blocks; i++) {
        char n[32];
        snprintf(n, sizeof n, "up2_extra.%d", i - 1);
        u = cblock(u, n, c, 1);
    }
    if (SC.scale == 4) {   /* (sr4: a second 2x stage of the same form, "up4"; its skip the input at 4x) */
        nt e4 = SC.shuffle ? nt_pixel_shuffle(nconv(u, "expand4", 8 * c, 3, 1), two) : up2(u);
        if (SC.up2_skip) e4 = cat2(e4, up2(up2(in)));
        u = cblock(e4, "up4", c, SC.res);
    }
    return nt_add(base, nconv(u, "out", 1, 1, 1));
}

/* the weights: NET_PT (a torch checkpoint, every parameter), else SSR_CKPT (an nwc checkpoint of scrollsr train; its scale is
   SSR_SCALE's), else the init. 0, or -1 */
static int ssr_weights(void)
{
    const char *c = getenv("SSR_CKPT");
    if (getenv("NET_PT") && *getenv("NET_PT")) return net_pt();
    if (c && *c && nt_load(c)) return fprintf(stderr, "scrollsr: SSR_CKPT %s: cannot load\n", c), -1;
    return 0;
}

/* ---- upscale: upscale.py's upscale_volume (mode unet), tiled and Hann-blended, streamed ----
   The tiles run a z row at a time. Hann windows are separable and the tile grid a product, so the blend's weight sum is
   Wz Wy Wx, known beforehand: an output plane is final once no later row reaches it, and only a slab of 2 tile depths of the
   output (2 tile x 2H x 2W floats) is kept. Final planes are mean-pooled by --down (1 or 2: the input grid) and written as zstd
   chunks; a second pass gives every chunk the z-score of the whole 2x output (its statistics summed at 2x as planes finish) and
   the input's scale. */
enum { ZC = 128 };   /* (output chunks: ZC^3) */
static int64_t *starts(int64_t len, int64_t tile, int64_t stride, int *n)
{
    int64_t *s = malloc(sizeof *s * (size_t)(len / stride + 3));
    *n = 0;
    if (len <= tile) return s[(*n)++] = 0, s;
    for (int64_t p = 0; p <= len - tile; p += stride) s[(*n)++] = p;
    if (s[*n - 1] != len - tile) s[(*n)++] = len - tile;
    return s;
}
static int64_t reflect(int64_t i, int64_t n) { return n == 1 ? 0 : i < n ? i : 2 * (n - 1) - i; }   /* (np.pad reflect, pad < n) */
static float *SSR_RAM;   /* (the staged f32 chunks in memory, chunk k at k ZC^3, when they fit SSR_RAM_GB (32): no staging files) */
static int64_t SSR_NC[3];
static int SSR_ZL = 3;   /* (zstd level of the f32 chunks; 0: stored raw - when they are only staging for the u8 / volcomp pass) */
static int chunk_io(const char *dir, int64_t cz, int64_t cy, int64_t cx, void *cb, int wr, size_t es)   /* es: element bytes */
{
    static void *z;
    static size_t cap;
    const size_t nb = (size_t)ZC * ZC * ZC * es;
    if (!z) cap = ZSTD_compressBound(nb), z = malloc(cap);
    char p[1200];
    snprintf(p, sizeof p, "%s/%lld.%lld.%lld", dir, (long long)cz, (long long)cy, (long long)cx);
    FILE *f = fopen(p, wr ? "wb" : "rb");
    if (!f) return -1;
    size_t zl;
    if (!SSR_ZL) zl = wr ? fwrite(cb, 1, nb, f) == nb : fread(cb, 1, nb, f) == nb;
    else if (wr) zl = ZSTD_compress(z, cap, cb, nb, SSR_ZL), zl = ZSTD_isError(zl) || fwrite(z, 1, zl, f) != zl ? 0 : zl;
    else zl = fread(z, 1, cap, f), zl = zl && ZSTD_decompress(cb, nb, z, zl) == nb;
    fclose(f);
    return zl ? 0 : -1;
}
/* planes [0, n) of the staged rows (n <= ZC, [n][sh[1]][sh[2]]) as chunk row cz */
static int write_row(const char *dir, int64_t cz, const float *st, int64_t n, const int64_t sh[3], float *cb)
{
    for (int64_t cy = 0; cy * ZC < sh[1]; cy++)
        for (int64_t cx = 0; cx * ZC < sh[2]; cx++) {
            for (int64_t a = 0; a < ZC; a++)
                for (int64_t b = 0; b < ZC; b++) {
                    const int64_t yy = cy * ZC + b, x0 = cx * ZC, nx = sh[2] - x0 < ZC ? sh[2] - x0 : ZC;
                    float *o = cb + (a * ZC + b) * ZC;
                    if (a < n && yy < sh[1]) memcpy(o, st + (a * sh[1] + yy) * sh[2] + x0, (size_t)nx * sizeof *o), memset(o + nx, 0, (size_t)(ZC - nx) * sizeof *o);
                    else memset(o, 0, ZC * sizeof *o);
                }
            if (SSR_RAM) memcpy(SSR_RAM + ((cz * SSR_NC[1] + cy) * SSR_NC[2] + cx) * (int64_t)ZC * ZC * ZC, cb, (size_t)ZC * ZC * ZC * sizeof *cb);
            else if (chunk_io(dir, cz, cy, cx, cb, 1, 4)) return -1;
        }
    return 0;
}
/* the second pass for u8 output, chunk-parallel (SSR_THREADS, default 8): each staged f32 chunk z-scored to the input's scale, rounded to
   u8 and written as zstd (level 3) or volcomp at step vq (>= 0: --vc; the chunk past the array's edge replicated first, so the codec's
   blocks see no false edge). One pass, no SSR_CMP (that stays serial) */
typedef struct { const char *dir; int64_t sh[3], nc[3]; double om, osd, sd, mu; float vq; atomic_llong next; atomic_int bad; } u8job;
static void *u8work(void *v)
{
    u8job *j = v;
    const size_t n = (size_t)ZC * ZC * ZC, cap = ZSTD_compressBound(n * 4) > VOLCOMP_ENCODE_BOUND ? ZSTD_compressBound(n * 4) : VOLCOMP_ENCODE_BOUND;
    float *cb = malloc(n * sizeof *cb);
    uint8_t *u = malloc(n), *z = malloc(cap);
    char p[1200];
    for (long long k; (k = atomic_fetch_add(&j->next, 1)) < j->nc[0] * j->nc[1] * j->nc[2];) {
        const int64_t cz = k / (j->nc[1] * j->nc[2]), cy = k / j->nc[2] % j->nc[1], cx = k % j->nc[2];
        snprintf(p, sizeof p, "%s/%lld.%lld.%lld", j->dir, (long long)cz, (long long)cy, (long long)cx);
        FILE *f = nullptr;
        size_t zl;
        if (SSR_RAM) memcpy(cb, SSR_RAM + k * (int64_t)n, n * sizeof *cb);
        else {
            f = fopen(p, "rb");
            zl = f ? fread(SSR_ZL ? (void *)z : (void *)cb, 1, SSR_ZL ? cap : n * 4, f) : 0;
            if (f) fclose(f);
            if (!zl || (SSR_ZL ? ZSTD_decompress(cb, n * 4, z, zl) != n * 4 : zl != n * 4)) { atomic_store(&j->bad, 1); continue; }
        }
        const int64_t e[3] = {j->sh[0] - cz * ZC < ZC ? j->sh[0] - cz * ZC : ZC, j->sh[1] - cy * ZC < ZC ? j->sh[1] - cy * ZC : ZC, j->sh[2] - cx * ZC < ZC ? j->sh[2] - cx * ZC : ZC};
        for (int64_t a = 0; a < ZC; a++)
            for (int64_t b = 0; b < ZC; b++)
                for (int64_t c = 0; c < ZC; c++) {
                    const int edge = j->vq >= 0 && (a >= e[0] || b >= e[1] || c >= e[2]);
                    const float x = edge ? cb[((a < e[0] ? a : e[0] - 1) * ZC + (b < e[1] ? b : e[1] - 1)) * ZC + (c < e[2] ? c : e[2] - 1)] : cb[(a * ZC + b) * ZC + c];
                    u[(a * ZC + b) * ZC + c] = (uint8_t)nearbyintf(fminf(fmaxf((float)((x - j->om) / j->osd * j->sd + j->mu), 0), 255));
                }
        if (j->vq >= 0) {
            if (volcomp_encode(u, j->vq, z, cap, &zl) != VOLCOMP_OK) { atomic_store(&j->bad, 1); continue; }
        } else if (ZSTD_isError(zl = ZSTD_compress(z, cap, u, n, 3))) { atomic_store(&j->bad, 1); continue; }
        if (!(f = fopen(p, "wb")) || fwrite(z, 1, zl, f) != zl) atomic_store(&j->bad, 1);
        if (f) fclose(f);
    }
    free(cb), free(u), free(z);
    return nullptr;
}
/* a tile's Hann-weighted output added into F (o: its corner; planes OH x OW), z planes split over threads (SSR_THREADS, 8) */
typedef struct { float *o; int64_t OH, OW, S2, z0, z1; const float *p, *hn; } blendj;
static void *blend_w(void *v)
{
    const blendj *j = v;
    for (int64_t z = j->z0; z < j->z1; z++)
        for (int64_t y = 0; y < j->S2; y++) {
            const float hzy = j->hn[z] * j->hn[y];
            float *o = j->o + (z * j->OH + y) * j->OW;
            const float *p = j->p + (z * j->S2 + y) * j->S2;
            for (int64_t x = 0; x < j->S2; x++) o[x] += p[x] * hzy * j->hn[x];
        }
    return nullptr;
}
static void blend_par(float *o, int64_t OH, int64_t OW, const float *p, int64_t S2, const float *hn)
{
    const int nt = getenv("SSR_THREADS") ? atoi(getenv("SSR_THREADS")) : 8, n = nt < 1 ? 1 : nt > 32 ? 32 : nt;
    pthread_t th[32];
    blendj j[32];
    for (int k = 0; k < n; k++) j[k] = (blendj){o, OH, OW, S2, S2 * k / n, S2 * (k + 1) / n, p, hn}, pthread_create(&th[k], nullptr, blend_w, &j[k]);
    for (int k = 0; k < n; k++) pthread_join(th[k], nullptr);
}
static int ssr_upscale(int argc, char **argv)
{
    const char *pos[16];
    int np = 0, down = 1, u8 = 0;
    float vq = -1;   /* (--vc Q: the u8 output as volcomp at step Q) */
    const int R = SC.scale;
    for (int i = 2; i < argc; i++)
        if (!strcmp(argv[i], "--down") && i + 1 < argc) down = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--u8")) u8 = 1;
        else if (!strcmp(argv[i], "--vc") && i + 1 < argc) vq = (float)atof(argv[++i]), u8 = 1;
        else if (np < 16) pos[np++] = argv[i];
    if (np < 2 || (!getenv("NET_PT") && !getenv("SSR_CKPT") && !getenv("SSR_RANDOM")) || down < 1 || R % down)   /* (SSR_RANDOM=1: the random init, a test) */
        return fprintf(stderr, "usage: NET_PT=ckpt.pt %s upscale IN.zarr OUT.zarr [tile=96 overlap=24 [z y x d h w]] [--down 1|2|4 (a divisor of the scale)] [--u8 | --vc Q (u8 as volcomp at step Q)]\n", argv[0]), 2;
    const int64_t T = np > 2 ? atoll(pos[2]) : 96, ov = np > 3 ? atoll(pos[3]) : 24, S2 = R * T;
    if (T % 4 || ov >= T || ov < 0) return fprintf(stderr, "scrollsr: tile %lld (a multiple of 4) and overlap %lld\n", (long long)T, (long long)ov), 2;
    nt_arr *a = nt_arr_open(pos[0]);
    if (!a) return fprintf(stderr, "scrollsr: %s: %s\n", pos[0], nt_data_error()), 1;
    int64_t box[6] = {0};
    nt_arr_shape(a, box + 3);
    if (np > 9)
        for (int i = 0; i < 6; i++) box[i] = atoll(pos[4 + i]);
    const int64_t d = box[3], h = box[4], w = box[5], hw = h * w;
    const double t0 = now();
    /* the statistics of the voxels > 0 (all of them when there are 1000 or fewer), population std; read in slabs */
    float *rd = malloc((size_t)(T * hw > ZC * ZC * ZC ? T * hw : ZC * ZC * ZC) * sizeof *rd);   /* (input rows; SSR_CMP chunks) */
    double sf = 0, qf = 0, sa = 0, qa = 0;
    int64_t nfg = 0;
    for (int64_t z = 0; z < d; z += T) {
        const int64_t nz = d - z < T ? d - z : T;
        if (nt_arr_read(a, (int64_t[]){box[0] + z, box[1], box[2], nz, h, w}, NT_D_F32, rd)) return fprintf(stderr, "scrollsr: read: %s\n", nt_data_error()), 1;
        for (int64_t i = 0; i < nz * hw; i++) {
            const double v = rd[i];
            sa += v, qa += v * v;
            if (v > 0) sf += v, qf += v * v, nfg++;
        }
    }
    const int fg = nfg > 1000;
    const double nn = fg ? (double)nfg : (double)(d * hw), mu = (fg ? sf : sa) / nn, sd = fmax(sqrt(fmax((fg ? qf : qa) / nn - mu * mu, 0)), 1e-6);
    const int64_t dp = d > T ? d : T, hp = h > T ? h : T, wp = w > T ? w : T, OH = R * hp, OW = R * wp;   /* (smaller: reflect-padded) */
    const int64_t od = R * d, oh = R * h, ow = R * w, sh[3] = {od / down, oh / down, ow / down};
    float *hn = malloc((size_t)S2 * sizeof *hn);
    for (int64_t i = 0; i < S2; i++) hn[i] = fmaxf((float)(0.5 - 0.5 * cos(2 * M_PI * (double)i / (double)(S2 - 1))), 1e-3f);
    int nz, ny, nx;
    int64_t *zs = starts(dp, T, T - ov, &nz), *ys = starts(hp, T, T - ov, &ny), *xs = starts(wp, T, T - ov, &nx);
    float *W[3];   /* the weight sums along each axis */
    const int64_t *st3[3] = {zs, ys, xs}, ext[3] = {R * dp, OH, OW};
    const int n3[3] = {nz, ny, nx};
    for (int k = 0; k < 3; k++) {
        W[k] = calloc((size_t)ext[k], sizeof *W[k]);
        for (int i = 0; i < n3[k]; i++)
            for (int64_t o = 0; o < S2; o++) W[k][R * st3[k][i] + o] += hn[o];
    }
    if (u8 && !getenv("SSR_CMP")) SSR_ZL = 0;   /* (the f32 chunks only staging: raw, 4 bytes a voxel on disk until the u8 pass) */
    if (u8 && !getenv("SSR_CMP")) {
        for (int k = 0; k < 3; k++) SSR_NC[k] = (sh[k] + ZC - 1) / ZC;
        const double gb = (double)(SSR_NC[0] * SSR_NC[1] * SSR_NC[2]) * ZC * ZC * ZC * 4 / 1e9, cap = getenv("SSR_RAM_GB") ? atof(getenv("SSR_RAM_GB")) : 32;
        if (gb <= cap) SSR_RAM = malloc((size_t)(gb * 1e9) + 64);
    }
    if (mkdir(pos[1], 0755) && errno != EEXIST) return fprintf(stderr, "scrollsr: cannot make %s\n", pos[1]), 1;
    char zp[1200];
    snprintf(zp, sizeof zp, "%s/.zarray", pos[1]);
    FILE *zf = fopen(zp, "w");
    if (!zf) return fprintf(stderr, "scrollsr: cannot write %s\n", zp), 1;
    fprintf(zf, "{\"zarr_format\": 2, \"shape\": [%lld, %lld, %lld], \"chunks\": [%d, %d, %d], \"dtype\": \"<f4\", \"compressor\": "
                "{\"id\": \"zstd\", \"level\": 3}, \"fill_value\": 0.0, \"order\": \"C\", \"filters\": null, \"dimension_separator\": \".\"}\n",
            (long long)sh[0], (long long)sh[1], (long long)sh[2], ZC, ZC, ZC);
    fclose(zf);
    float *in = malloc((size_t)(T * hp * wp) * sizeof *in), *F = calloc((size_t)(S2 * OH * OW), sizeof *F);
    float *stg = malloc((size_t)(ZC * sh[1] * sh[2]) * sizeof *stg), *cb = malloc((size_t)ZC * ZC * ZC * sizeof *cb);
    float *tin = nt_host_alloc((size_t)(T * T * T) * sizeof *tin), *tout = nt_host_alloc((size_t)(S2 * S2 * S2) * sizeof *tout);
    double first = 0, run = 0, m1 = 0, m2 = 0, tw = 0, tb = 0;   /* (tw: chunk-row writes; tb: the blend and plane finishing) */
    int ntl = 0;
    int64_t fb = 0, ns = 0, crow = 0;   /* F's first plane (2x output), staged planes, chunk rows written */
    for (int iz = 0; iz < nz; iz++) {
        const int64_t z0 = zs[iz], nr = d - z0 < T ? d - z0 : T;   /* (the input rows, z-scored, reflect-padded) */
        if (nt_arr_read(a, (int64_t[]){box[0] + z0, box[1], box[2], nr, h, w}, NT_D_F32, rd)) return fprintf(stderr, "scrollsr: read: %s\n", nt_data_error()), 1;
        for (int64_t z = 0; z < T; z++)
            for (int64_t y = 0; y < hp; y++)
                for (int64_t x = 0; x < wp; x++)
                    in[(z * hp + y) * wp + x] = (rd[((reflect(z0 + z, d) - z0) * h + reflect(y, h)) * w + reflect(x, w)] - (float)mu) / (float)sd;
        for (int iy = 0; iy < ny; iy++)
            for (int ix = 0; ix < nx; ix++) {
                const int64_t y0 = ys[iy], x0 = xs[ix];
                for (int64_t z = 0; z < T; z++)
                    for (int64_t y = 0; y < T; y++) memcpy(tin + (z * T + y) * T, in + (z * hp + y0 + y) * wp + x0, (size_t)T * sizeof *tin);
                const double ts = now();
                nt_step_begin();
                NP.k = 0;
                nt_out(net_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, T, T, T}, tin), 0), tout);
                nt_step_end();
                if (!ntl) {
                    first = now() - ts;
                    if (ssr_weights()) return 1;   /* (the parameters exist now: the checkpoint's values, and the tile again) */
                    nt_step_begin();
                    NP.k = 0;
                    nt_out(net_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, T, T, T}, tin), 0), tout);
                    nt_step_end();
                } else run += now() - ts;
                ntl++;
                const double tb0 = now();
                blend_par(F + ((R * z0 - fb) * OH + R * y0) * OW + R * x0, OH, OW, tout, S2, hn);
                tb += now() - tb0;
            }
        /* the planes no later row reaches: divided by the weight sums, counted, pooled, staged and written by chunk rows */
        const int64_t fe = iz + 1 < nz ? R * zs[iz + 1] : R * dp;
        for (int64_t p = fb; p < fe && p < od; p++) {
            float *f = F + (p - fb) * OH * OW;
            for (int64_t y = 0; y < oh; y++)
                for (int64_t x = 0; x < ow; x++) {
                    const float r = f[y * OW + x] / fmaxf(W[0][p] * W[1][y] * W[2][x], 1e-6f);
                    f[y * OW + x] = r, m1 += r, m2 += (double)r * r;
                }
            if ((p + 1) % down) continue;
            float *s = stg + ns * sh[1] * sh[2];
            for (int64_t y = 0; y < sh[1]; y++)
                for (int64_t x = 0; x < sh[2]; x++)
                    if (down == 1) s[y * sh[2] + x] = f[y * OW + x];
                    else if (down == 2) {
                        const float *g = f - OH * OW;   /* (the plane pair p - 1, p: the 2x form's sum, its order kept) */
                        const int64_t i = 2 * y * OW + 2 * x;
                        s[y * sh[2] + x] = (g[i] + g[i + 1] + g[i + OW] + g[i + OW + 1] + f[i] + f[i + 1] + f[i + OW] + f[i + OW + 1]) * 0.125f;
                    } else {   /* (the down^3 block ending at plane p: planes p - down + 1 .. p, all in F - fb is a multiple of R) */
                        float a = 0;
                        for (int dz = 0; dz < down; dz++)
                            for (int dy = 0; dy < down; dy++)
                                for (int dx = 0; dx < down; dx++) a += f[-(int64_t)dz * OH * OW + (down * y + dy) * OW + down * x + dx];
                        s[y * sh[2] + x] = a / (float)(down * down * down);
                    }
            if (++ns == ZC) {
                const double tw0 = now();
                if (write_row(pos[1], crow++, stg, ns, sh, cb)) return fprintf(stderr, "scrollsr: cannot write %s\n", pos[1]), 1;
                tw += now() - tw0;
                ns = 0;
            }
        }
        const int64_t keep = fb + S2 - fe;   /* (planes of F the next row adds to) */
        if (keep > 0) memmove(F, F + (fe - fb) * OH * OW, (size_t)(keep * OH * OW) * sizeof *F);
        memset(F + (keep > 0 ? keep : 0) * OH * OW, 0, (size_t)((S2 - (keep > 0 ? keep : 0)) * OH * OW) * sizeof *F);
        fb = fe;
    }
    if (ns && write_row(pos[1], crow++, stg, ns, sh, cb)) return fprintf(stderr, "scrollsr: cannot write %s\n", pos[1]), 1;
    nt_arr_close(a);
    /* the z-score of the 2x output and the input's scale, chunk by chunk (SSR_CMP: the difference to another upscale) */
    const double no = (double)(od * oh * ow), om = m1 / no, osd = fmax(sqrt(fmax(m2 / no - om * om, 0)), 1e-6);
    const char *cmp = getenv("SSR_CMP");
    const int par = u8 && !(cmp && *cmp);
    const double tp0 = now();
    if (par) {   /* (u8 / volcomp: chunk-parallel) */
        static u8job j;
        j = (u8job){.dir = pos[1], .om = om, .osd = osd, .sd = sd, .mu = mu, .vq = vq};
        for (int k = 0; k < 3; k++) j.sh[k] = sh[k], j.nc[k] = (sh[k] + ZC - 1) / ZC;
        const int nth = getenv("SSR_THREADS") ? atoi(getenv("SSR_THREADS")) : 8;
        pthread_t th[64];
        const int nt = nth < 1 ? 1 : nth > 64 ? 64 : nth;
        for (int k = 0; k < nt; k++) pthread_create(&th[k], nullptr, u8work, &j);
        for (int k = 0; k < nt; k++) pthread_join(th[k], nullptr);
        if (atomic_load(&j.bad)) return fprintf(stderr, "scrollsr: the u8 pass failed on %s\n", pos[1]), 1;
        printf("scrollsr upscale: tiles %.1f s, blend %.1f s, staging writes %.1f s, u8%s pass %.1f s (%d threads)\n", run + first, tb, tw,
               vq >= 0 ? " / volcomp" : "", now() - tp0, nt);
    }
    nt_arr *c = cmp && *cmp ? nt_arr_open(cmp) : nullptr;
    int64_t cs[3] = {0};
    if (c) nt_arr_shape(c, cs);
    if (cmp && *cmp && (!c || cs[0] != sh[0] || cs[1] != sh[1] || cs[2] != sh[2])) fprintf(stderr, "scrollsr: SSR_CMP %s: not an upscale of this box\n", cmp), c = nullptr;
    double e = 0, e2 = 0, rs1 = 0, rs2 = 0;
    for (int64_t cz = 0; !par && cz * ZC < sh[0]; cz++)
        for (int64_t cy = 0; cy * ZC < sh[1]; cy++)
            for (int64_t cx = 0; cx * ZC < sh[2]; cx++) {
                if (chunk_io(pos[1], cz, cy, cx, cb, 0, 4)) return fprintf(stderr, "scrollsr: cannot read back %s\n", pos[1]), 1;
                for (int64_t i = 0; i < ZC * ZC * ZC; i++) {
                    cb[i] = (float)((cb[i] - om) / osd * sd + mu);
                    if (u8) cb[i] = nearbyintf(fminf(fmaxf(cb[i], 0), 255)), ((uint8_t *)cb)[i] = (uint8_t)cb[i];   /* (in place: byte i <= float i) */
                }
                if (chunk_io(pos[1], cz, cy, cx, cb, 1, u8 ? 1 : 4)) return fprintf(stderr, "scrollsr: cannot write %s\n", pos[1]), 1;
                if (u8)
                    for (int64_t i = ZC * ZC * ZC - 1; i >= 0; i--) cb[i] = ((uint8_t *)cb)[i];   /* (back to floats for SSR_CMP) */
                if (!c) continue;
                const int64_t n0 = sh[0] - cz * ZC < ZC ? sh[0] - cz * ZC : ZC, n1 = sh[1] - cy * ZC < ZC ? sh[1] - cy * ZC : ZC, n2 = sh[2] - cx * ZC < ZC ? sh[2] - cx * ZC : ZC;
                if (nt_arr_read(c, (int64_t[]){cz * ZC, cy * ZC, cx * ZC, n0, n1, n2}, NT_D_F32, rd)) { c = nullptr; continue; }
                for (int64_t i = 0; i < n0; i++)
                    for (int64_t j = 0; j < n1; j++)
                        for (int64_t k = 0; k < n2; k++) {
                            const double r = rd[(i * n1 + j) * n2 + k], dd = fabs((double)cb[(i * ZC + j) * ZC + k] - r);
                            e = fmax(e, dd), e2 += dd * dd, rs1 += r, rs2 += r * r;
                        }
            }
    if (u8) {   /* (the array's type: u8 since the second pass) */
        char vcz[96];
        if (vq >= 0) snprintf(vcz, sizeof vcz, "{\"id\": \"volcomp\", \"q\": %g}", (double)vq);
        else snprintf(vcz, sizeof vcz, "{\"id\": \"zstd\", \"level\": 3}");
        if (!(zf = fopen(zp, "w"))) return fprintf(stderr, "scrollsr: cannot write %s\n", zp), 1;
        fprintf(zf, "{\"zarr_format\": 2, \"shape\": [%lld, %lld, %lld], \"chunks\": [%d, %d, %d], \"dtype\": \"|u1\", \"compressor\": "
                    "%s, \"fill_value\": 0, \"order\": \"C\", \"filters\": null, \"dimension_separator\": \".\"}\n",
                (long long)sh[0], (long long)sh[1], (long long)sh[2], ZC, ZC, ZC, vcz);
        fclose(zf);
    }
    if (c) {
        const double n = (double)(sh[0] * sh[1] * sh[2]), rm = rs1 / n, rsd = sqrt(fmax(rs2 / n - rm * rm, 0));
        printf("scrollsr upscale against %s: max %.3g rms %.3g (of its std %.4g)\n", cmp, e / rsd, sqrt(e2 / n) / rsd, rsd);
        nt_arr_close(c);
    }
    printf("scrollsr upscale %lldx%lldx%lld -> %lldx%lldx%lld%s: %d tiles of %lld^3 (overlap %lld), first %.2f s (compile), then %.2f ms a "
           "tile; %.2f s in all (mu %.4g sd %.4g)\n", (long long)d, (long long)h, (long long)w, (long long)sh[0], (long long)sh[1],
           (long long)sh[2], down > 1 ? " (mean-pooled back)" : "", ntl, (long long)T, (long long)ov, first, ntl > 1 ? run / (ntl - 1) * 1e3 : 0.0, now() - t0, mu, sd);
    free(rd), free(in), free(F), free(stg), free(cb), free(hn), free(zs), free(ys), free(xs), free(W[0]), free(W[1]), free(W[2]), free(SSR_RAM), SSR_RAM = nullptr;
    nt_free_all();
    return 0;
}

/* ---- train / eval on sr pairs (mega tools/sr4pairs.py: DIR/lr.u8.zst C^3 (64), DIR/hr.u8.zst (R C)^3, u8 z y x zstd frames;
   INDEX: name split kind scroll scan lr_um hr_um dir, '#' comments) ----
   scrollsr train INDEX OUTDIR [steps=20000]: random SSR_CROP^3 (32) input crops of the train split, B SSR_B (2), flips and axis
   permutations, made ahead of the step by SSR_WORKERS (6) threads (0: in the step's thread, one fixed order); input and target each z-scored by its own pair's foreground (voxels > 0) statistics, the way upscale's input is
   and its output is given back; loss: L1 over the target's foreground. AdamW, SSR_LR (2e-4), linear warm-up of 500 steps and
   a cosine to 0.05x; SSR_INIT=file.pt: the torch checkpoint's parameters of the same names (r7_clean: everything but expand4 /
   up4, new at scale 4); SSR_CKPT: resume (weights and optimiser); OUTDIR/ckpt-<step>.nwc every SSR_SAVE (2000) steps and
   last.nwc at the end; the held split's eval (below; SSR_EVALN pairs, 200) every SSR_EVAL (2000) steps.
   scrollsr eval INDEX [held|train] [max=400]: per kind (deg, real), the mean PSNR of the net (SSR_CKPT / NET_PT) and of trilinear
   upsampling on SSR_EVALCROP^3 (48) input crops at each pair's centre, both matched to the target's foreground mean and std,
   scored on the target's foreground with a border of R voxels left out; and on its sheet edges (the voxels of the top 20% of the
   target's gradient magnitude). SSR_TWICE=1 with a 2x net (scale 2: r7_clean) on 4x pairs: the net applied twice, its 2x
   output fed back as it is (mega2's G2 baseline "2x scrollsr^2"). */
typedef struct { char dir[600]; int held, real; } ssr_pair;
static int ssr_index(const char *path, ssr_pair **out)
{
    FILE *f = fopen(path, "r");
    if (!f) return fprintf(stderr, "scrollsr: cannot open %s\n", path), -1;
    char ln[2048];
    int n = 0, cap = 0;
    ssr_pair *P = nullptr;
    while (fgets(ln, sizeof ln, f)) {
        if (ln[0] == '#' || ln[0] == '\n') continue;
        char *fld[8] = {0}, *sv = nullptr;
        int k = 0;
        for (char *t = strtok_r(ln, "\t\n", &sv); t && k < 8; t = strtok_r(nullptr, "\t\n", &sv)) fld[k++] = t;
        if (k < 8) continue;
        if (n == cap) P = realloc(P, (size_t)(cap = cap ? 2 * cap : 1024) * sizeof *P);
        snprintf(P[n].dir, sizeof P[n].dir, "%s", fld[7]);
        P[n].held = !strcmp(fld[1], "held"), P[n].real = !strcmp(fld[2], "real"), n++;
    }
    fclose(f);
    *out = P;
    return n;
}
/* a pair's volume: DIR/NAME (x.u8.zst: n bytes of zstd), else DIR/x.zarr (the same n voxels as a u8 zarr: the volcomp form the pair
   sets move to, one cube of side cbrt(n)) */
static uint8_t *ssr_zread(const char *dir, const char *name, int64_t n)
{
    char p[700];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) {
        const char *e = strstr(name, ".u8.zst");
        snprintf(p, sizeof p, "%s/%.*s.zarr", dir, e ? (int)(e - name) : (int)strlen(name), name);
        nt_arr *a = nt_arr_open(p);
        if (!a) return fprintf(stderr, "scrollsr: cannot open %s/%s or %s\n", dir, name, p), nullptr;
        int64_t sh[3];
        nt_arr_shape(a, sh);
        uint8_t *o = sh[0] * sh[1] * sh[2] == n ? malloc((size_t)n) : nullptr;
        nt_arr_cache(a, 0);
        const int bad = !o || nt_arr_read(a, (int64_t[]){0, 0, 0, sh[0], sh[1], sh[2]}, NT_D_U8, o);
        nt_arr_close(a);
        if (bad) return fprintf(stderr, "scrollsr: %s: not %lld voxels of u8\n", p, (long long)n), free(o), nullptr;
        return o;
    }
    fseek(f, 0, SEEK_END);
    const long L = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *z = malloc((size_t)L);
    uint8_t *o = malloc((size_t)n);
    const int ok = fread(z, 1, (size_t)L, f) == (size_t)L && ZSTD_decompress(o, (size_t)n, z, (size_t)L) == (size_t)n;
    fclose(f), free(z);
    if (!ok) return fprintf(stderr, "scrollsr: %s: not %lld bytes of zstd\n", p, (long long)n), free(o), nullptr;
    return o;
}
static void ssr_stats(const uint8_t *v, int64_t n, double *mu, double *sd)   /* (the foreground's; all voxels if 1000 or fewer) */
{
    double s = 0, q = 0, sa = 0, qa = 0;
    int64_t k = 0;
    for (int64_t i = 0; i < n; i++) {
        const double x = v[i];
        sa += x, qa += x * x;
        if (v[i]) s += x, q += x * x, k++;
    }
    const int fg = k > 1000;
    const double nn = fg ? (double)k : (double)n;
    *mu = (fg ? s : sa) / nn, *sd = fmax(sqrt(fmax((fg ? q : qa) / nn - *mu * *mu, 0)), 1e-6);
}
/* the c^3 crop at o (input voxels) of a pair, and its (R c)^3 target, axes permuted (perm) and flipped (flip's bits); z-scored;
   m: the target's foreground */
static void ssr_crop(const uint8_t *lr, const uint8_t *hr, int64_t C, int R, const int64_t o[3], int64_t c, const int perm[3], int flip,
                     double ml, double sl, double mh, double sh, float *x, float *t, float *m)
{
    for (int pass = 0; pass < 2; pass++) {
        const int64_t S = pass ? R * C : C, n = pass ? R * c : c, oo[3] = {pass ? R * o[0] : o[0], pass ? R * o[1] : o[1], pass ? R * o[2] : o[2]};
        const uint8_t *v = pass ? hr : lr;
        for (int64_t a = 0; a < n; a++)
            for (int64_t b = 0; b < n; b++)
                for (int64_t d = 0; d < n; d++) {
                    const int64_t q[3] = {a, b, d};
                    int64_t src[3];
                    for (int k = 0; k < 3; k++) src[perm[k]] = flip >> k & 1 ? n - 1 - q[k] : q[k];
                    const uint8_t u = v[((oo[0] + src[0]) * S + oo[1] + src[1]) * S + oo[2] + src[2]];
                    const int64_t i = (a * n + b) * n + d;
                    if (pass) t[i] = (float)((u - mh) / sh), m[i] = u > 0;
                    else x[i] = (float)((u - ml) / sl);
                }
    }
}
/* trilinear upsampling by R (align_corners false, edge-clamped: nt_upsample_linear's) of a c^3 cube */
static void ssr_tri(const float *x, int64_t c, int R, float *y)
{
    const int64_t n = R * c;
    for (int64_t a = 0; a < n; a++)
        for (int64_t b = 0; b < n; b++)
            for (int64_t d = 0; d < n; d++) {
                double w[3];
                int64_t i0[3], i1[3];
                const int64_t q[3] = {a, b, d};
                for (int k = 0; k < 3; k++) {
                    double s = ((double)q[k] + 0.5) / R - 0.5;
                    if (s < 0) s = 0;
                    i0[k] = (int64_t)s, i1[k] = i0[k] + 1 < c ? i0[k] + 1 : c - 1, w[k] = s - (double)i0[k];
                }
                double v = 0;
                for (int k = 0; k < 8; k++) {
                    const int64_t z = k & 1 ? i1[0] : i0[0], yy = k & 2 ? i1[1] : i0[1], xx = k & 4 ? i1[2] : i0[2];
                    v += (k & 1 ? w[0] : 1 - w[0]) * (k & 2 ? w[1] : 1 - w[1]) * (k & 4 ? w[2] : 1 - w[2]) * x[(z * c + yy) * c + xx];
                }
                y[(a * n + b) * n + d] = (float)v;
            }
}
/* PSNR (u8 units: the target's std sh) of p against t (both z-scored; p matched to t's foreground mean and std first) over the
   foreground m inside a border bd; e: on the edge voxels (the top 20% of t's gradient magnitude) */
static void ssr_psnr(const float *p, const float *t, const float *m, int64_t n, int64_t bd, double sh, double *all, double *e)
{
    double s = 0, q = 0, k = 0, ts = 0, tq = 0;
    for (int64_t i = 0; i < n * n * n; i++)
        if (m[i]) s += p[i], q += (double)p[i] * p[i], ts += t[i], tq += (double)t[i] * t[i], k++;
    const double pm = k ? s / k : 0, ps = k ? fmax(sqrt(fmax(q / k - pm * pm, 0)), 1e-6) : 1;
    const double tm = k ? ts / k : 0, tsd = k ? fmax(sqrt(fmax(tq / k - tm * tm, 0)), 1e-6) : 1;
    double *g = malloc(sizeof *g * (size_t)(n * n * n)), *gs;
    int64_t ng = 0;
    for (int64_t a = bd; a < n - bd; a++)
        for (int64_t b = bd; b < n - bd; b++)
            for (int64_t d = bd; d < n - bd; d++) {
                const int64_t i = (a * n + b) * n + d;
                if (!m[i]) continue;
                const double gz = t[i + n * n] - t[i - n * n], gy = t[i + n] - t[i - n], gx = t[i + 1] - t[i - 1];
                g[ng++] = gz * gz + gy * gy + gx * gx;
            }
    gs = malloc(sizeof *gs * (size_t)(ng ? ng : 1));
    memcpy(gs, g, sizeof *g * (size_t)ng);
    qsort(gs, (size_t)ng, sizeof *gs, cmpd);
    const double thr = ng ? gs[(int64_t)(0.8 * (double)(ng - 1))] : 0;
    double se = 0, see = 0;
    int64_t j = 0, ne = 0;
    for (int64_t a = bd; a < n - bd; a++)
        for (int64_t b = bd; b < n - bd; b++)
            for (int64_t d = bd; d < n - bd; d++) {
                const int64_t i = (a * n + b) * n + d;
                if (!m[i]) continue;
                const double r = ((p[i] - pm) / ps * tsd + tm - t[i]) * sh, r2 = r * r;
                se += r2;
                if (g[j++] >= thr) see += r2, ne++;
            }
    *all = ng ? 10 * log10(255.0 * 255.0 / fmax(se / (double)ng, 1e-12)) : 0;
    *e = ne ? 10 * log10(255.0 * 255.0 / fmax(see / (double)ne, 1e-12)) : 0;
    free(g), free(gs);
}
static int ssr_eval_run(const ssr_pair *P, int np, int held, int max)
{
    const int tw = SC.scale == 2 && getenv("SSR_TWICE") && atoi(getenv("SSR_TWICE")), R = tw ? 4 : SC.scale;   /* (2x net twice on 4x pairs) */
    const int64_t C = 64, c = getenv("SSR_EVALCROP") ? atoll(getenv("SSR_EVALCROP")) : 48, n = R * c;
    float *x = nt_host_alloc((size_t)(c * c * c) * sizeof *x), *y = nt_host_alloc((size_t)(n * n * n) * sizeof *y);
    float *y1 = tw ? nt_host_alloc((size_t)(8 * c * c * c) * sizeof *y1) : nullptr;
    float *t = malloc((size_t)(n * n * n) * sizeof *t), *m = malloc((size_t)(n * n * n) * sizeof *m), *tr = malloc((size_t)(n * n * n) * sizeof *tr);
    double acc[2][4] = {{0}};
    int cnt[2] = {0}, seen = 0;
    for (int i = 0; i < np && seen < max; i++) {
        if (P[i].held != held) continue;
        uint8_t *lr = ssr_zread(P[i].dir, "lr.u8.zst", C * C * C), *hr = lr ? ssr_zread(P[i].dir, "hr.u8.zst", R * C * R * C * R * C) : nullptr;
        if (!hr) { free(lr); continue; }
        double ml, sl, mh, sh;
        ssr_stats(lr, C * C * C, &ml, &sl), ssr_stats(hr, R * C * R * C * R * C, &mh, &sh);
        const int64_t o[3] = {(C - c) / 2, (C - c) / 2, (C - c) / 2};
        ssr_crop(lr, hr, C, R, o, c, (const int[]){0, 1, 2}, 0, ml, sl, mh, sh, x, t, m);
        nt_step_begin();
        NP.k = 0;
        nt_out(net_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, c, c, c}, x), 0), tw ? y1 : y);
        nt_step_end();
        if (tw) {   /* (the 2x output is in the input's z-scored units, as upscale gives it back: fed in as it is) */
            nt_step_begin();
            NP.k = 0;
            nt_out(net_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, 2 * c, 2 * c, 2 * c}, y1), 0), y);
            nt_step_end();
        }
        ssr_tri(x, c, R, tr);
        double a, e, ta, te;
        ssr_psnr(y, t, m, n, R, sh, &a, &e), ssr_psnr(tr, t, m, n, R, sh, &ta, &te);
        const int k = P[i].real;
        acc[k][0] += a, acc[k][1] += e, acc[k][2] += ta, acc[k][3] += te, cnt[k]++, seen++;
        free(lr), free(hr);
    }
    for (int k = 0; k < 2; k++)
        if (cnt[k])
            printf("scrollsr eval %s %s: %d pairs: PSNR %s %.2f trilinear %.2f (%+.2f dB); edges %s %.2f trilinear %.2f (%+.2f dB)\n",
                   held ? "held" : "train", k ? "real" : "deg", cnt[k], tw ? "2x^2" : "net", acc[k][0] / cnt[k], acc[k][2] / cnt[k],
                   (acc[k][0] - acc[k][2]) / cnt[k], tw ? "2x^2" : "net", acc[k][1] / cnt[k], acc[k][3] / cnt[k], (acc[k][1] - acc[k][3]) / cnt[k]);
    fflush(stdout);
    nt_host_free(x), nt_host_free(y), free(t), free(m), free(tr);
    if (y1) nt_host_free(y1);
    return cnt[0] + cnt[1] ? 0 : -1;
}
static int ssr_eval(int argc, char **argv)
{
    if (argc < 3) return fprintf(stderr, "usage: SSR_CKPT=x.nwc SSR_SCALE=4 %s eval INDEX [held|train] [max=400]\n", argv[0]), 2;
    ssr_pair *P;
    const int np = ssr_index(argv[2], &P);
    if (np <= 0) return 1;
    const int64_t c = getenv("SSR_EVALCROP") ? atoll(getenv("SSR_EVALCROP")) : 48;
    float *x = nt_host_alloc((size_t)(c * c * c) * sizeof *x);
    memset(x, 0, (size_t)(c * c * c) * sizeof *x);
    nt_step_begin();   /* (the parameters, then their values) */
    NP.k = 0;
    (void)net_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, c, c, c}, x), 0);
    nt_step_end();
    nt_host_free(x);
    if (ssr_weights()) return 1;
    const int r = ssr_eval_run(P, np, argc > 3 ? !strcmp(argv[3], "held") : 1, argc > 4 ? atoi(argv[4]) : 400);
    free(P);
    nt_free_all();
    return r ? 1 : 0;
}
/* the train samples: a random train pair (20 tries at a readable one), a random crop, axis permutation and flips (ssr_crop) */
typedef struct {
    const ssr_pair *P;
    const int *tr;
    int ntr, R;
    int64_t C, c;
} ssr_src;
static int ssr_sample(const ssr_src *S, uint64_t *s, float *x, float *t, float *m, double *mfg)
{
    static const int PERM[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    const int64_t C = S->C, c = S->c, R = S->R, n3 = R * c * R * c * R * c;
    uint8_t *lr = nullptr, *hr = nullptr;
    for (int tries = 0; !hr; tries++) {
        if (tries == 20) return free(lr), -1;
        const ssr_pair *q = &S->P[S->tr[rng(s) % (uint64_t)S->ntr]];
        free(lr), lr = ssr_zread(q->dir, "lr.u8.zst", C * C * C), hr = lr ? ssr_zread(q->dir, "hr.u8.zst", R * C * R * C * R * C) : nullptr;
    }
    double ml, sl, mh, sh;
    ssr_stats(lr, C * C * C, &ml, &sl), ssr_stats(hr, R * C * R * C * R * C, &mh, &sh);
    const int64_t o3[3] = {(int64_t)(rng(s) % (uint64_t)(C - c + 1)), (int64_t)(rng(s) % (uint64_t)(C - c + 1)), (int64_t)(rng(s) % (uint64_t)(C - c + 1))};
    ssr_crop(lr, hr, C, (int)R, o3, c, PERM[rng(s) % 6], (int)(rng(s) & 7), ml, sl, mh, sh, x, t, m);
    double f = 0;
    for (int64_t i = 0; i < n3; i++) f += m[i];
    *mfg = f;
    free(lr), free(hr);
    return 0;
}
/* the prefetch queue: nw workers fill a ring of ns slots (x, t, m, the foreground count), the step takes them in turn */
typedef struct {
    float *x, *t, *m;
    double mfg;
    int full, err;
} ssr_slot;
typedef struct {
    const ssr_src *S;
    ssr_slot *sl;
    int ns, nw, head, tail, stop;   /* (head: the next slot the step takes; tail: the next a worker claims) */
    uint64_t seed;
    pthread_t *th;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} ssr_q;
typedef struct {
    ssr_q *q;
    int id;
} ssr_warg;
static void *ssr_worker(void *a)
{
    ssr_q *q = ((ssr_warg *)a)->q;
    uint64_t s = q->seed ^ (0x9e3779b97f4a7c15ull * (uint64_t)(((ssr_warg *)a)->id + 1));
    free(a);
    for (;;) {
        pthread_mutex_lock(&q->mu);
        while (!q->stop && q->tail - q->head >= q->ns) pthread_cond_wait(&q->cv, &q->mu);
        if (q->stop) return pthread_mutex_unlock(&q->mu), nullptr;
        ssr_slot *e = &q->sl[q->tail++ % q->ns];
        pthread_mutex_unlock(&q->mu);
        const int err = ssr_sample(q->S, &s, e->x, e->t, e->m, &e->mfg);
        pthread_mutex_lock(&q->mu);
        e->err = err, e->full = 1;
        pthread_cond_broadcast(&q->cv);
        pthread_mutex_unlock(&q->mu);
    }
}
static void ssr_qstart(ssr_q *q, const ssr_src *S, int nw, int ns, uint64_t seed)
{
    const int64_t c3 = S->c * S->c * S->c, n3 = c3 * S->R * S->R * S->R;
    q->S = S, q->nw = nw, q->ns = ns, q->seed = seed, q->sl = calloc((size_t)ns, sizeof *q->sl), q->th = malloc(sizeof *q->th * (size_t)nw);
    for (int i = 0; i < ns; i++)
        q->sl[i].x = malloc((size_t)c3 * sizeof(float)), q->sl[i].t = malloc((size_t)n3 * sizeof(float)), q->sl[i].m = malloc((size_t)n3 * sizeof(float));
    pthread_mutex_init(&q->mu, nullptr), pthread_cond_init(&q->cv, nullptr);
    for (int i = 0; i < nw; i++) {
        ssr_warg *a = malloc(sizeof *a);
        a->q = q, a->id = i;
        pthread_create(&q->th[i], nullptr, ssr_worker, a);
    }
}
static int ssr_pop(ssr_q *q, float *x, float *t, float *m, double *mfg)
{
    const int64_t c3 = q->S->c * q->S->c * q->S->c, n3 = c3 * q->S->R * q->S->R * q->S->R;
    pthread_mutex_lock(&q->mu);
    ssr_slot *e = &q->sl[q->head % q->ns];
    while (!e->full) pthread_cond_wait(&q->cv, &q->mu);
    pthread_mutex_unlock(&q->mu);
    const int err = e->err;
    if (!err) memcpy(x, e->x, (size_t)c3 * sizeof *x), memcpy(t, e->t, (size_t)n3 * sizeof *t), memcpy(m, e->m, (size_t)n3 * sizeof *m), *mfg = e->mfg;
    pthread_mutex_lock(&q->mu);
    e->full = 0, q->head++;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
    return err;
}
static void ssr_qstop(ssr_q *q)
{
    if (!q->th) return;
    pthread_mutex_lock(&q->mu);
    q->stop = 1;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
    for (int i = 0; i < q->nw; i++) pthread_join(q->th[i], nullptr);   /* (a worker inside ssr_sample finishes its sample first) */
    for (int i = 0; i < q->ns; i++) free(q->sl[i].x), free(q->sl[i].t), free(q->sl[i].m);
    free(q->sl), free(q->th), q->th = nullptr;
}
static int ssr_train(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: SSR_SCALE=4 %s train INDEX OUTDIR [steps=20000]\n", argv[0]), 2;
    ssr_pair *P;
    const int np = ssr_index(argv[2], &P);
    if (np <= 0) return 1;
    int *tr = malloc(sizeof *tr * (size_t)np), ntr = 0, nheld = 0;
    for (int i = 0; i < np; i++)
        if (P[i].held) nheld++;
        else tr[ntr++] = i;
    if (!ntr) return fprintf(stderr, "scrollsr train: no train pairs in %s\n", argv[2]), 1;
    if (mkdir(argv[3], 0755) && errno != EEXIST) return fprintf(stderr, "scrollsr: cannot make %s\n", argv[3]), 1;
    const int steps = argc > 4 ? atoi(argv[4]) : 20000, R = SC.scale, B = getenv("SSR_B") ? atoi(getenv("SSR_B")) : 2;
    const int64_t C = 64, c = getenv("SSR_CROP") ? atoll(getenv("SSR_CROP")) : 32, n = R * c, c3 = c * c * c, n3 = n * n * n;
    const int sv = getenv("SSR_SAVE") ? atoi(getenv("SSR_SAVE")) : 2000, ev = getenv("SSR_EVAL") ? atoi(getenv("SSR_EVAL")) : 2000;
    const double lr0 = getenv("SSR_LR") ? atof(getenv("SSR_LR")) : 2e-4;
    if (c % 4 || c > C || B < 1) return fprintf(stderr, "scrollsr train: SSR_CROP %lld (a multiple of 4, at most %lld), SSR_B %d\n", (long long)c, (long long)C, B), 2;
    float *x = nt_host_alloc((size_t)(B * c3) * sizeof *x), *t = nt_host_alloc((size_t)(B * n3) * sizeof *t), *m = nt_host_alloc((size_t)(B * n3) * sizeof *m);
    float *l = nt_host_alloc(sizeof *l);
    memset(x, 0, (size_t)(B * c3) * sizeof *x);
    nt_step_begin();
    NP.k = 0;
    (void)net_forward(nt_input_ref(NT_F32, 5, (int64_t[]){B, 1, c, c, c}, x), 1);
    nt_step_end();
    nt_opt o = {0};
    nt_opt_init(&o, NT_ADAMW, NP.ntr, NP.tr);
    o.lr = lr0, o.wd = 1e-4;
    const char *in = getenv("SSR_INIT");
    if (in && *in) {
        const int k = nt_load_pt(in, getenv("NET_PT_KEY") ? getenv("NET_PT_KEY") : NET_PT_DICT, nullptr);
        int got = 0;
        for (int i = 0; i < NP.n; i++) got += nt_pt_loaded(NP.p[i]);
        if (k < 0) return fprintf(stderr, "scrollsr train: SSR_INIT %s: not a torch checkpoint\n", in), 1;
        printf("scrollsr train: SSR_INIT %s: %d of %d parameters\n", in, got, NP.n);
    }
    if (getenv("SSR_CKPT") && *getenv("SSR_CKPT") && nt_load_opt(getenv("SSR_CKPT"), &o)) return fprintf(stderr, "scrollsr train: SSR_CKPT: cannot load\n"), 1;
    printf("scrollsr train: scale %d, base %d, %d train / %d held pairs, B %d crop %lld^3 -> %lld^3, lr %.3g, %d steps, %.2fM parameters\n", R,
           SC.base, ntr, nheld, B, (long long)c, (long long)n, lr0, steps, (double)NP.count / 1e6);
    fflush(stdout);
    uint64_t s = getenv("SSR_SEED") ? strtoull(getenv("SSR_SEED"), nullptr, 10) : 0x5eed5eedull;
    /* SSR_WORKERS (6) threads make the samples ahead of the step (0: the step's own thread makes them, the one fixed order) */
    const int nw = getenv("SSR_WORKERS") ? atoi(getenv("SSR_WORKERS")) : 6;
    ssr_src SS = {P, tr, ntr, R, C, c};
    ssr_q Q = {0};
    if (nw > 0) ssr_qstart(&Q, &SS, nw, 2 * nw + B, s);
    double tl = 0, t0 = now(), tio = 0;
    int nl = 0, nrep = 0;
    char path[800];
    for (int it = (int)o.t; it < steps; it++) {
        const double ti = now();
        double mfg = 0;
        for (int b = 0; b < B; b++) {
            double f1;
            if (nw ? ssr_pop(&Q, x + b * c3, t + b * n3, m + b * n3, &f1) : ssr_sample(&SS, &s, x + b * c3, t + b * n3, m + b * n3, &f1))
                return fprintf(stderr, "scrollsr train: 20 unreadable pairs in a row\n"), ssr_qstop(&Q), 1;
            mfg += f1;
        }
        const double sc = (double)(B * n3) / fmax(mfg, 1);   /* (the mask scaled: the loss is the foreground's mean) */
        for (int64_t i = 0; i < B * n3; i++) m[i] = (float)(m[i] * sc);
        tio += now() - ti;
        const double w = it < 500 ? (it + 1) / 500.0 : 1, f = (double)(it > 500 ? it - 500 : 0) / fmax(steps - 500, 1);
        o.lr = lr0 * w * (0.05 + 0.95 * 0.5 * (1 + cos(M_PI * f)));
        nt_step_begin();
        NP.k = 0;
        nt X = nt_input_ref(NT_F32, 5, (int64_t[]){B, 1, c, c, c}, x), Y = net_forward(X, 1);
        nt T = nt_input_ref(NT_F32, 5, (int64_t[]){B, 1, n, n, n}, t), M = nt_input_ref(NT_F32, 5, (int64_t[]){B, 1, n, n, n}, m);
        nt L = nt_mean_all(nt_mul(nt_abs(nt_sub(Y, T)), M));
        nt *g = malloc((size_t)NP.ntr * sizeof *g);
        nt_grad(L, NP.ntr, NP.tr, g);
        nt_opt_step(&o, g);
        free(g);
        nt_out(L, l);
        nt_step_end();
        if (isfinite(*l)) tl += *l, nl++;
        else if (nrep++ < 20) fprintf(stderr, "scrollsr train: step %d: loss %g\n", it + 1, (double)*l);
        if ((it + 1) % 100 == 0 || it + 1 == steps) {
            printf("step %d loss %.4f lr %.3g %.0f ms/step (data %.0f)\n", it + 1, nl ? tl / nl : NAN, o.lr, (now() - t0) * 10, tio * 10);
            fflush(stdout);
            tl = 0, nl = 0, t0 = now(), tio = 0;
        }
        if ((it + 1) % sv == 0 || it + 1 == steps) {
            snprintf(path, sizeof path, it + 1 == steps ? "%s/last.nwc" : "%s/ckpt-%d.nwc", argv[3], it + 1);
            if (nt_save_opt(path, &o)) return fprintf(stderr, "scrollsr train: cannot save %s\n", path), ssr_qstop(&Q), 1;
        }
        if (nheld && ((it + 1) % ev == 0 || it + 1 == steps)) {
            printf("eval at step %d:\n", it + 1);
            ssr_eval_run(P, np, 1, getenv("SSR_EVALN") ? atoi(getenv("SSR_EVALN")) : 200);
            t0 = now();
        }
    }
    ssr_qstop(&Q);
    nt_opt_free(&o);
    free(P), free(tr);
    nt_free_all();
    return 0;
}
static int ssr_main(int argc, char **argv)
{
    if (argc > 3 && !strcmp(argv[1], "train")) return ssr_cfg(), ssr_train(argc, argv);   /* (train INDEX OUTDIR; train [steps [P]]: net.h's synthetic step, the smoke's) */
    if (argc > 1 && !strcmp(argv[1], "eval")) return ssr_cfg(), ssr_eval(argc, argv);
    if (argc > 1 && !strcmp(argv[1], "upscale")) return ssr_cfg(), ssr_upscale(argc, argv);
    return -1;
}
