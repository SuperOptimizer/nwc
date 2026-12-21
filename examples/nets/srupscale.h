/* srupscale.h: the streamed, Hann-tiled upscale of a zarr volume (scrollsr's; shared with sr2). The includer defines, before it:
   SRU_SCALE (the net's scale, an int expression), SRU_FWD(x) (the net's 1-channel output tensor for the tile x [1][1][T^3]),
   SRU_WEIGHTS() (loads the weights once the parameters exist: 0, or -1) and SRU_HAVE_WEIGHTS (an expression: weights given); or, instead
   of SRU_FWD, SRU_TILE: a function (float *tin, int64_t T, float *tout) running its own steps (sr2's flow sampler). */
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/stat.h>
#include <zstd.h>
#include "volcomp.h"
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
#ifndef SRU_TILE
static void sru_tile(float *tin, int64_t T, float *tout)   /* (one step: the net's output for the tile) */
{
    nt_step_begin();
    NP.k = 0;
    nt_out(SRU_FWD(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, T, T, T}, tin)), tout);
    nt_step_end();
}
#else
#define sru_tile SRU_TILE
#endif
static int ssr_upscale(int argc, char **argv)
{
    const char *pos[16];
    int np = 0, down = 1, u8 = 0;
    float vq = -1;   /* (--vc Q: the u8 output as volcomp at step Q) */
    const int R = SRU_SCALE;
    for (int i = 2; i < argc; i++)
        if (!strcmp(argv[i], "--down") && i + 1 < argc) down = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--u8")) u8 = 1;
        else if (!strcmp(argv[i], "--vc") && i + 1 < argc) vq = (float)atof(argv[++i]), u8 = 1;
        else if (np < 16) pos[np++] = argv[i];
    if (np < 2 || !(SRU_HAVE_WEIGHTS) || down < 1 || R % down)   /* (SSR_RANDOM=1: the random init, a test) */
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
                sru_tile(tin, T, tout);
                if (!ntl) {
                    first = now() - ts;
                    if (SRU_WEIGHTS()) return 1;   /* (the parameters exist now: the checkpoint's values, and the tile again) */
                    sru_tile(tin, T, tout);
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
