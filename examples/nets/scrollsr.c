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
   Modes besides the harness': build/examples/nets/scrollsr upscale IN OUT [tile=96 overlap=24 [z y x d h w]] (NET_PT required)
   upscales the zarr array IN (or a box of it) the way upscale_volume does - z-scored by the statistics of its voxels > 0,
   tiles Hann-weighted and summed, the result z-scored and given the input's scale back - into OUT, an f32 zarr v2 array
   (zstd chunks of 128^3); SSR_CMP=<another OUT> prints the difference to it. */
#define NET_NAME "scrollsr"
#define NET_PT_DICT "state_dict"
#define NET_MAIN_EXTRA ssr_main
#include "net.h"
#include "nt_data.h"
#include <errno.h>
#include <sys/stat.h>
#include <zstd.h>

static struct {
    int init, base, in_ch, shuffle, res, up2_blocks, up2_skip;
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
    const char *f = getenv("NET_PT");
    char *j = f && *f ? nt_pt_json(f, "config") : nullptr;
    if (f && *f && !j) fprintf(stderr, "scrollsr: %s has no config; defaults\n", f);
    SC.base = jval(j, "base_ch", getenv("SSR_BASE") ? atoi(getenv("SSR_BASE")) : 48);
    SC.in_ch = jval(j, "in_ch", jval(j, "use_dog", 1) ? 2 : 1);
    const char *h = j ? strstr(j, "\"head\"") : nullptr;
    SC.shuffle = h ? strstr(h, "\"shuffle\"") == strchr(h + 6, '"') : getenv("SSR_HEAD") && !strcmp(getenv("SSR_HEAD"), "shuffle");
    SC.res = jval(j, "res_block", 0), SC.up2_blocks = jval(j, "up2_blocks", 1), SC.up2_skip = jval(j, "up2_skip", 0);
    if (jval(j, "scale", 2) != 2) fprintf(stderr, "scrollsr: only scale 2 is ported\n"), exit(2);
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
    nt base = up2(x);
    nt e = SC.shuffle ? nt_pixel_shuffle(nconv(u1, "expand", 8 * c, 3, 1), two) : up2(u1);
    if (SC.up2_skip) e = cat2(e, up2(in));
    nt u = cblock(e, "up2", c, SC.res);
    for (int i = 1; i < SC.up2_blocks; i++) {
        char n[32];
        snprintf(n, sizeof n, "up2_extra.%d", i - 1);
        u = cblock(u, n, c, 1);
    }
    return nt_add(base, nconv(u, "out", 1, 1, 1));
}

/* ---- upscale: upscale.py's upscale_volume (mode unet), tiled and Hann-blended ---- */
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
static int zarr_write_zstd(const char *dir, const int64_t sh[3], const float *v)
{
    enum { C = 128 };
    char p[1200];
    if (mkdir(dir, 0755) && errno != EEXIST) return -1;
    snprintf(p, sizeof p, "%s/.zarray", dir);
    FILE *f = fopen(p, "w");
    if (!f) return -1;
    fprintf(f, "{\"zarr_format\": 2, \"shape\": [%lld, %lld, %lld], \"chunks\": [%d, %d, %d], \"dtype\": \"<f4\", \"compressor\": "
               "{\"id\": \"zstd\", \"level\": 3}, \"fill_value\": 0.0, \"order\": \"C\", \"filters\": null, \"dimension_separator\": \".\"}\n",
            (long long)sh[0], (long long)sh[1], (long long)sh[2], C, C, C);
    fclose(f);
    const size_t nb = (size_t)C * C * C * sizeof(float), cap = ZSTD_compressBound(nb);
    float *cb = malloc(nb);
    void *z = malloc(cap);
    for (int64_t cz = 0; cz * C < sh[0]; cz++)
        for (int64_t cy = 0; cy * C < sh[1]; cy++)
            for (int64_t cx = 0; cx * C < sh[2]; cx++) {
                for (int64_t a = 0; a < C; a++)
                    for (int64_t b = 0; b < C; b++)
                        for (int64_t c = 0; c < C; c++) {
                            const int64_t zz = cz * C + a, yy = cy * C + b, xx = cx * C + c;
                            cb[(a * C + b) * C + c] = zz < sh[0] && yy < sh[1] && xx < sh[2] ? v[(zz * sh[1] + yy) * sh[2] + xx] : 0;
                        }
                const size_t zl = ZSTD_compress(z, cap, cb, nb, 3);
                snprintf(p, sizeof p, "%s/%lld.%lld.%lld", dir, (long long)cz, (long long)cy, (long long)cx);
                if (ZSTD_isError(zl) || !(f = fopen(p, "wb")) || fwrite(z, 1, zl, f) != zl) return free(cb), free(z), -1;
                fclose(f);
            }
    free(cb), free(z);
    return 0;
}
static int ssr_upscale(int argc, char **argv)
{
    if (argc < 4 || !getenv("NET_PT"))
        return fprintf(stderr, "usage: NET_PT=ckpt.pt %s upscale IN.zarr OUT.zarr [tile=96 overlap=24 [z y x d h w]]\n", argv[0]), 2;
    const int64_t T = argc > 4 ? atoll(argv[4]) : 96, ov = argc > 5 ? atoll(argv[5]) : 24, S2 = 2 * T;
    if (T % 4 || ov >= T || ov < 0) return fprintf(stderr, "scrollsr: tile %lld (a multiple of 4) and overlap %lld\n", (long long)T, (long long)ov), 2;
    nt_arr *a = nt_arr_open(argv[2]);
    if (!a) return fprintf(stderr, "scrollsr: %s: %s\n", argv[2], nt_data_error()), 1;
    int64_t box[6] = {0};
    nt_arr_shape(a, box + 3);
    if (argc > 11)
        for (int i = 0; i < 6; i++) box[i] = atoll(argv[6 + i]);
    const int64_t d = box[3], h = box[4], w = box[5], nv = d * h * w;
    float *v = malloc((size_t)nv * sizeof *v);
    if (nt_arr_read(a, box, NT_D_F32, v)) return fprintf(stderr, "scrollsr: read: %s\n", nt_data_error()), 1;
    nt_arr_close(a);
    const double t0 = now();
    /* the statistics of the voxels > 0 (all of them when there are 1000 or fewer), population std */
    int64_t nfg = 0;
    for (int64_t i = 0; i < nv; i++) nfg += v[i] > 0;
    const int fg = nfg > 1000;
    double s1 = 0, s2 = 0;
    for (int64_t i = 0; i < nv; i++)
        if (!fg || v[i] > 0) s1 += v[i];
    const double mu = s1 / (double)(fg ? nfg : nv);
    for (int64_t i = 0; i < nv; i++)
        if (!fg || v[i] > 0) s2 += (v[i] - mu) * (v[i] - mu);
    const double sd = fmax(sqrt(s2 / (double)(fg ? nfg : nv)), 1e-6);
    const int64_t dp = d > T ? d : T, hp = h > T ? h : T, wp = w > T ? w : T;   /* (smaller volumes reflect-padded to a tile) */
    float *vz = malloc((size_t)(dp * hp * wp) * sizeof *vz);
    for (int64_t z = 0; z < dp; z++)
        for (int64_t y = 0; y < hp; y++)
            for (int64_t x = 0; x < wp; x++)
                vz[(z * hp + y) * wp + x] = (float)((v[(reflect(z, d) * h + reflect(y, h)) * w + reflect(x, w)] - (float)mu) / (float)sd);
    free(v);
    const int64_t no = 8 * dp * hp * wp;
    float *acc = calloc((size_t)no, sizeof *acc), *wacc = calloc((size_t)no, sizeof *wacc), *hn = malloc((size_t)S2 * sizeof *hn);
    for (int64_t i = 0; i < S2; i++) hn[i] = fmaxf((float)(0.5 - 0.5 * cos(2 * M_PI * (double)i / (double)(S2 - 1))), 1e-3f);
    int nz, ny, nx;
    int64_t *zs = starts(dp, T, T - ov, &nz), *ys = starts(hp, T, T - ov, &ny), *xs = starts(wp, T, T - ov, &nx);
    float *tin = nt_host_alloc((size_t)(T * T * T) * sizeof *tin), *tout = nt_host_alloc((size_t)(S2 * S2 * S2) * sizeof *tout);
    double first = 0, run = 0;
    int ntl = 0;
    for (int iz = 0; iz < nz; iz++)
        for (int iy = 0; iy < ny; iy++)
            for (int ix = 0; ix < nx; ix++) {
                const int64_t z0 = zs[iz], y0 = ys[iy], x0 = xs[ix];
                for (int64_t z = 0; z < T; z++)
                    for (int64_t y = 0; y < T; y++)
                        memcpy(tin + (z * T + y) * T, vz + ((z0 + z) * hp + y0 + y) * wp + x0, (size_t)T * sizeof *tin);
                const double ts = now();
                nt_step_begin();
                NP.k = 0;
                nt_out(net_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, T, T, T}, tin), 0), tout);
                nt_step_end();
                if (!ntl) {
                    first = now() - ts;
                    if (net_pt()) return 1;   /* (the parameters exist now: the checkpoint's values, and the tile again) */
                    nt_step_begin();
                    NP.k = 0;
                    nt_out(net_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, T, T, T}, tin), 0), tout);
                    nt_step_end();
                } else run += now() - ts;
                ntl++;
                for (int64_t z = 0; z < S2; z++)
                    for (int64_t y = 0; y < S2; y++) {
                        const float hzy = hn[z] * hn[y];
                        float *o = acc + ((2 * z0 + z) * 2 * hp + 2 * y0 + y) * 2 * wp + 2 * x0, *ow = wacc + (o - acc);
                        const float *p = tout + (z * S2 + y) * S2;
                        for (int64_t x = 0; x < S2; x++) {
                            const float wv = hzy * hn[x];
                            o[x] += p[x] * wv, ow[x] += wv;
                        }
                    }
            }
    /* the crop to 2x the volume, z-scored, back to the input's scale */
    const int64_t od = 2 * d, oh = 2 * h, ow_ = 2 * w, nout = od * oh * ow_;
    float *out = malloc((size_t)nout * sizeof *out);
    double m1 = 0, m2 = 0;
    for (int64_t z = 0; z < od; z++)
        for (int64_t y = 0; y < oh; y++)
            for (int64_t x = 0; x < ow_; x++) {
                const int64_t i = (z * 2 * hp + y) * 2 * wp + x;
                const float r = acc[i] / fmaxf(wacc[i], 1e-6f);
                out[(z * oh + y) * ow_ + x] = r, m1 += r;
            }
    m1 /= (double)nout;
    for (int64_t i = 0; i < nout; i++) m2 += (out[i] - m1) * (out[i] - m1);
    const double osd = fmax(sqrt(m2 / (double)nout), 1e-6);
    for (int64_t i = 0; i < nout; i++) out[i] = (float)((out[i] - m1) / osd * sd + mu);
    const double tc = now() - t0;
    const char *cmp = getenv("SSR_CMP");   /* (SSR_CMP=zarr: the largest and rms difference to another upscale of the same box) */
    if (cmp && *cmp) {
        nt_arr *c = nt_arr_open(cmp);
        int64_t cs[3] = {0};
        if (c) nt_arr_shape(c, cs);
        float *r = c && cs[0] == od && cs[1] == oh && cs[2] == ow_ ? malloc((size_t)nout * sizeof *r) : nullptr;
        if (!r || nt_arr_read(c, (int64_t[]){0, 0, 0, od, oh, ow_}, NT_D_F32, r)) fprintf(stderr, "scrollsr: SSR_CMP %s: not an upscale of this box\n", cmp);
        else {
            double e = 0, e2 = 0, rm = 0, rv = 0;
            for (int64_t i = 0; i < nout; i++) rm += r[i];
            rm /= (double)nout;
            for (int64_t i = 0; i < nout; i++) {
                const double dd = fabs((double)out[i] - r[i]);
                e = fmax(e, dd), e2 += dd * dd, rv += (r[i] - rm) * (r[i] - rm);
            }
            const double rs = sqrt(rv / (double)nout);
            printf("scrollsr upscale against %s: max %.3g rms %.3g (of its std %.4g)\n", cmp, e / rs, sqrt(e2 / (double)nout) / rs, rs);
        }
        free(r);
        if (c) nt_arr_close(c);
    }
    if (zarr_write_zstd(argv[3], (int64_t[]){od, oh, ow_}, out)) return fprintf(stderr, "scrollsr: cannot write %s\n", argv[3]), 1;
    printf("scrollsr upscale %lldx%lldx%lld -> %lldx%lldx%lld: %d tiles of %lld^3 (overlap %lld), first %.2f s (compile), then %.2f ms a "
           "tile; %.2f s in all (mu %.4g sd %.4g)\n", (long long)d, (long long)h, (long long)w, (long long)od, (long long)oh,
           (long long)ow_, ntl, (long long)T, (long long)ov, first, ntl > 1 ? run / (ntl - 1) * 1e3 : 0.0, tc, mu, sd);
    free(vz), free(acc), free(wacc), free(hn), free(out), free(zs), free(ys), free(xs);
    nt_free_all();
    return 0;
}
static int ssr_main(int argc, char **argv)
{
    if (argc > 1 && !strcmp(argv[1], "upscale")) return ssr_cfg(), ssr_upscale(argc, argv);
    return -1;
}
