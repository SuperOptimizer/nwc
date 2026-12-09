/* sparsevol: spatial sparsity on a real multi-resolution zarr volume (a pyramid VOL/0, VOL/1, ..., value 0 = masked / empty).
     build/examples/sparsevol stats VOL LEVEL [tile=256] [threads=16]
        the coarse level's occupancy against level 0: blocks of the coarse voxel (f^3) empty at level 0 and at the coarse level,
        tiles the coarse mask (dilated by 1) skips, and false negatives (level-0 nonzeros in blocks the coarse level calls
        empty) before and after the dilation
     build/examples/sparsevol bench P C B: 8 chained 3^3 convs at P^3 x C, dense and block-masked (blocks of B, 100/50/25/10% active)
     build/examples/sparsevol infer VOL LEVEL z y x d h w [block=0] [outdir]
        the papyrus U-Net (volinfer's, random weights, frozen GN) over the box of VOL/0: dense, then the coarse mask VOL/LEVEL
        skipping tiles (unread), then (block > 0) block-sparse convs inside the tiles run; end-to-end times (reading included,
        and writing a zarr per run under outdir when given), tiles skipped, the difference against dense */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nt.h"
#include "nt_data.h"

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

/* ---- stats ---- */
typedef struct {
    nt_arr *a;
    const int64_t *S, *Ms, *f;
    const uint8_t *M, *D;          /* coarse mask, dilated by 1 */
    int64_t slab, next, nslab;
    pthread_mutex_t mu;
    int64_t nz, fn0, fn1;          /* level-0 nonzeros; in coarse-empty blocks; in dilated-coarse-empty blocks */
    uint8_t *occ;                  /* per coarse voxel: a level-0 nonzero in its block */
} sjob;
static void *sworker(void *arg)
{
    sjob *j = arg;
    const int64_t *S = j->S, *Ms = j->Ms, *f = j->f;
    uint8_t *buf = malloc((size_t)(j->slab * S[1] * S[2]));
    int64_t nz = 0, fn0 = 0, fn1 = 0;
    for (;;) {
        pthread_mutex_lock(&j->mu);
        const int64_t s = j->next++;
        pthread_mutex_unlock(&j->mu);
        if (s >= j->nslab) break;
        const int64_t z0 = s * j->slab, d = z0 + j->slab <= S[0] ? j->slab : S[0] - z0;
        if (nt_arr_read(j->a, (int64_t[]){z0, 0, 0, d, S[1], S[2]}, NT_D_U8, buf)) fprintf(stderr, "read: %s\n", nt_data_error()), exit(1);
        for (int64_t z = 0; z < d; z++)
            for (int64_t y = 0; y < S[1]; y++) {
                const uint8_t *r = buf + (z * S[1] + y) * S[2];
                const int64_t cz = (z0 + z) / f[0], cy = y / f[1], cb = (cz * Ms[1] + cy) * Ms[2];
                for (int64_t x = 0; x < S[2]; x++)
                    if (r[x]) {
                        const int64_t c = cb + x / f[2];
                        nz++, fn0 += !j->M[c], fn1 += !j->D[c];
                        j->occ[c] = 1;   /* (races write the same 1) */
                    }
            }
    }
    pthread_mutex_lock(&j->mu);
    j->nz += nz, j->fn0 += fn0, j->fn1 += fn1;
    pthread_mutex_unlock(&j->mu);
    free(buf);
    return nullptr;
}

static int stats(const char *vol, int level, int64_t tile, int nth)
{
    char p0[1024], pk[1024];
    snprintf(p0, sizeof p0, "%s/0", vol), snprintf(pk, sizeof pk, "%s/%d", vol, level);
    nt_arr *a0 = nt_arr_open(p0), *ak = nt_arr_open(pk);
    if (!a0 || !ak) return fprintf(stderr, "open: %s\n", nt_data_error()), 1;
    int64_t S[3], Ms[3], f[3];
    nt_arr_shape(a0, S), nt_arr_shape(ak, Ms);
    for (int a = 0; a < 3; a++) f[a] = (S[a] + Ms[a] - 1) / Ms[a];
    const int64_t MV = Ms[0] * Ms[1] * Ms[2];
    uint8_t *M = malloc((size_t)MV), *D = calloc((size_t)MV, 1), *occ = calloc((size_t)MV, 1);
    if (nt_arr_read(ak, (int64_t[]){0, 0, 0, Ms[0], Ms[1], Ms[2]}, NT_D_U8, M)) return fprintf(stderr, "read: %s\n", nt_data_error()), 1;
    int64_t mz = 0, dz = 0;
    for (int64_t z = 0; z < Ms[0]; z++)
        for (int64_t y = 0; y < Ms[1]; y++)
            for (int64_t x = 0; x < Ms[2]; x++) {
                int v = 0;
                for (int64_t i = z - 1; i <= z + 1 && !v; i++)
                    for (int64_t k = y - 1; k <= y + 1 && !v; k++)
                        for (int64_t l = x - 1; l <= x + 1 && !v; l++)
                            if (i >= 0 && k >= 0 && l >= 0 && i < Ms[0] && k < Ms[1] && l < Ms[2]) v = M[(i * Ms[1] + k) * Ms[2] + l] != 0;
                D[(z * Ms[1] + y) * Ms[2] + x] = (uint8_t)v;
                mz += !M[(z * Ms[1] + y) * Ms[2] + x], dz += !v;
            }
    const double t0 = now();
    sjob j = {.a = a0, .S = S, .Ms = Ms, .f = f, .M = M, .D = D, .slab = 4 * f[0], .occ = occ};
    j.nslab = (S[0] + j.slab - 1) / j.slab;
    pthread_mutex_init(&j.mu, nullptr);
    pthread_t th[64];
    if (nth > 64) nth = 64;
    for (int i = 0; i < nth; i++) pthread_create(&th[i], nullptr, sworker, &j);
    for (int i = 0; i < nth; i++) pthread_join(th[i], nullptr);
    int64_t oz = 0, fnb0 = 0, fnb1 = 0;
    for (int64_t i = 0; i < MV; i++) oz += !occ[i], fnb0 += occ[i] && !M[i], fnb1 += occ[i] && !D[i];
    /* tiles of side `tile` (input extent) on a grid: skipped when the dilated coarse mask over them is empty */
    int64_t nt = 0, ns = 0, ntrue = 0;
    for (int64_t z = 0; z < S[0]; z += tile)
        for (int64_t y = 0; y < S[1]; y += tile)
            for (int64_t x = 0; x < S[2]; x += tile) {
                int any = 0, anytrue = 0;
                for (int64_t i = z / f[0]; i <= (z + tile - 1) / f[0] && i < Ms[0]; i++)
                    for (int64_t k = y / f[1]; k <= (y + tile - 1) / f[1] && k < Ms[1]; k++)
                        for (int64_t l = x / f[2]; l <= (x + tile - 1) / f[2] && l < Ms[2]; l++)
                            any |= D[(i * Ms[1] + k) * Ms[2] + l], anytrue |= occ[(i * Ms[1] + k) * Ms[2] + l];
                nt++, ns += !any, ntrue += !anytrue;
            }
    printf("%s: level 0 %lldx%lldx%lld, level %d %lldx%lldx%lld (f %lld), scanned in %.1f s\n", vol, (long long)S[0], (long long)S[1], (long long)S[2], level,
           (long long)Ms[0], (long long)Ms[1], (long long)Ms[2], (long long)f[0], now() - t0);
    printf("  blocks of %lld^3: empty at level 0 %.1f%%, coarse-empty %.1f%%, coarse-empty after dilation 1: %.1f%%\n", (long long)f[0], 100.0 * oz / MV,
           100.0 * mz / MV, 100.0 * dz / MV);
    printf("  false negatives: level-0 nonzeros in coarse-empty blocks %lld of %lld (%.2e), in %lld blocks; after dilation %lld (%.2e), in %lld blocks\n",
           (long long)j.fn0, (long long)j.nz, (double)j.fn0 / (double)(j.nz ? j.nz : 1), (long long)fnb0, (long long)j.fn1,
           (double)j.fn1 / (double)(j.nz ? j.nz : 1), (long long)fnb1);
    printf("  tiles of %lld^3: %lld, skipped by the dilated coarse mask %.1f%% (truly empty at level 0: %.1f%%)\n", (long long)tile, (long long)nt,
           100.0 * ns / nt, 100.0 * ntrue / nt);
    nt_arr_close(a0), nt_arr_close(ak);
    free(M), free(D), free(occ);
    return 0;
}

/* ---- infer: volinfer's papyrus U-Net ---- */
enum { L = 4 };
static const int width[L] = {16, 32, 64, 96};
static nt W[64], Gg[64], Bb[64];
static int nw;
static nt param(const char *pfx, int i, int co, int ci, int k)
{
    char nm[32];
    snprintf(nm, sizeof nm, "%s%d", pfx, i);
    nt w = nt_param(nm, 5, (int64_t[]){co, ci, k, k, k});
    nt_init_he(w, (int64_t)ci * k * k * k, (uint64_t)i + 1);
    return w;
}
static void make(void)
{
    int ci = 1, i = 0;
    for (int l = 0; l < L; l++) {
        W[i] = param("e", i, width[l], ci, 3), i++;
        W[i] = param("e", i, width[l], width[l], 3), i++;
        ci = width[l];
    }
    for (int l = L - 2; l >= 0; l--) W[i] = param("d", i, width[l], width[l + 1] + width[l], 3), i++, W[i] = param("d", i, width[l], width[l], 3), i++;
    W[i] = param("h", i, 1, width[0], 1), i++;
    nw = i;
    for (int j = 0; j < nw - 1; j++) {
        char nm[32];
        const int64_t c = nt_dim(W[j], 0);
        snprintf(nm, sizeof nm, "g%d", j), Gg[j] = nt_param(nm, 1, &c), nt_init_uniform(Gg[j], 1, 1, 0);
        snprintf(nm, sizeof nm, "b%d", j), Bb[j] = nt_param(nm, 1, &c), nt_init_uniform(Bb[j], -0.1, 0.1, 100 + (uint64_t)j);
    }
}
static nt cgr(nt x, int j, int stride)
{
    const int p[3] = {1, 1, 1}, s[3] = {stride, stride, stride};
    nt y = nt_conv(x, W[j], s, p, nullptr, 1);
    return nt_relu(nt_group_norm_frozen(y, (int)nt_dim(y, 1) / 8, Gg[j], Bb[j], nullptr, nullptr, 1e-5));
}
static nt unet(void *ctx, nt x)
{
    (void)ctx;
    nt skip[L], h = nt_muls(x, 1.0 / 255);
    int j = 0;
    for (int l = 0; l < L; l++) {
        h = cgr(h, j++, l ? 2 : 1);
        h = cgr(h, j++, 1);
        skip[l] = h;
    }
    for (int l = L - 2; l >= 0; l--) {
        h = nt_upsample_linear(h, (int64_t[]){nt_dim(skip[l], 2), nt_dim(skip[l], 3), nt_dim(skip[l], 4)}, 0);
        h = cgr(nt_concat(2, (nt[]){h, skip[l]}, 1), j++, 1);
        h = cgr(h, j++, 1);
    }
    return nt_conv(h, W[j], nullptr, nullptr, nullptr, 1);
}

static int infer(const char *vol, int level, const int64_t box[6], int block, const char *outdir)
{
    char p0[1024], pk[1024];
    snprintf(p0, sizeof p0, "%s/0", vol), snprintf(pk, sizeof pk, "%s/%d", vol, level);
    nt_arr *a = nt_arr_open(p0);
    if (!a) return fprintf(stderr, "open: %s\n", nt_data_error()), 1;
    make();
    const int64_t V = box[3] * box[4] * box[5];
    float *out[2] = {malloc((size_t)V * sizeof(float)), malloc((size_t)V * sizeof(float))};
    /* a warm-up run on a small box compiles and tunes the tile program (the tile is fixed, so all runs share it) */
    for (int r = 0; r < (block > 0 ? 2 : 1); r++) {   /* (the block-sparse tile program too) */
        nt_vol_opts w = {.cin = 1, .arr = &a, .box = {box[0], box[1], box[2], 256, 256, 256}, .dst = out[0], .tile = {256, 256, 256}, .block = r ? block : 0};
        if (nt_infer_volume(unet, nullptr, &w)) return 1;
    }
    const char *nm[4] = {"dense", "mask", "mask+thr", "+block"};
    for (int r = 0; r < (block > 0 ? 4 : 3); r++) {
        char od[1100];
        snprintf(od, sizeof od, "%s/%s", outdir ? outdir : "", nm[r]);
        nt_vol_opts o = {.cin = 1, .arr = &a, .dst = out[r ? 1 : 0], .tile = {256, 256, 256}, .dst_zarr = outdir ? od : nullptr, .verbose = 1};
        memcpy(o.box, box, sizeof o.box);
        if (r) o.mask_zarr = pk, o.empty = NT_EMPTY_NET;
        if (r >= 2) o.skip_below = 1;
        if (r == 3) o.block = block;
        const double t0 = now();
        if (nt_infer_volume(unet, nullptr, &o)) return 1;
        const double t = now() - t0;
        float *ref = out[0], *got = out[r ? 1 : 0];
        double md = 0, mx = 0;
        int64_t nd = 0;
        for (int64_t i = 0; i < V; i++) {
            mx = fmax(mx, fabs(ref[i]));
            const double e = fabs(got[i] - ref[i]);
            md = fmax(md, e), nd += e > 1e-3 * fabs(ref[i]) + 1e-6;
        }
        printf("%-10s %lld tiles of %lld^3, %lld skipped (%.1f%%)%s: %.2f s end to end (tiles %.2f s), %.3g voxels/s; vs dense max diff %.2e (of %.2e), %.2e of voxels differ\n",
               nm[r], (long long)o.ntiles, (long long)o.tile_used[0], (long long)o.tiles_skipped, 100.0 * o.tiles_skipped / o.ntiles,
               r == 3 ? " + blocks" : "", t, o.first_s + o.seconds, V / t, md, mx, (double)nd / V);
        if (r == 3) printf("           active blocks in the tiles run: %.1f%%\n", 100 * o.block_frac);
        fflush(stdout);
    }
    nt_arr_close(a);
    return 0;
}

/* ---- bench: 8 chained 3^3 convs C -> C at P^3 (input and weights on the device), blocks of B active at fraction p ---- */
static int bench(int64_t P, int C, int B, int only)
{
    nt x = nt_param("bx", 5, (int64_t[]){1, C, P, P, P}), w[8];
    nt_init_normal(x, 1, 1);
    for (int i = 0; i < 8; i++) {
        char nm[16];
        snprintf(nm, sizeof nm, "bw%d", i);
        w[i] = nt_param(nm, 5, (int64_t[]){C, C, 3, 3, 3}), nt_init_he(w[i], C * 27, 9 + (uint64_t)i);
    }
    const int64_t nb = (P + B - 1) / B, NB = nb * nb * nb;
    float *m = malloc((size_t)NB * sizeof *m);
    const double fr[5] = {-1, 1, 0.5, 0.25, 0.1};
    double t1 = 0;
    for (int f = 0; f < 5; f++) {
        if (only >= 0 && f != only) continue;
        uint64_t s = 12345;
        for (int64_t i = 0; i < NB; i++) s = s * 6364136223846793005ull + 1442695040888963407ull, m[i] = (double)(s >> 11) / 9007199254740992.0 < fr[f];
        double best = 1e30;
        float out;
        for (int it = 0; it < 12; it++) {
            const double t0 = now();
            nt_step_begin();
            if (f) nt_sparse_begin(nt_input(NT_F32, 5, (int64_t[]){1, 1, nb, nb, nb}, m), B, (int64_t[]){P, P, P});
            nt h = x;
            for (int i = 0; i < 8; i++) h = nt_relu(nt_conv(h, w[i], nullptr, (int[]){1, 1, 1}, nullptr, 1));
            nt_out(nt_sum_all(nt_slice(h, (int64_t[]){0, 0, 0, 0, 0}, (int64_t[]){1, 1, 1, 1, 1})), &out);
            nt_step_end();
            if (it > 1) best = fmin(best, now() - t0);
        }
        if (!f) t1 = best;
        printf("P %lld C %d blocks %d^3, %s %.2f: %.2f ms a step of 8 convs (%.2fx dense)\n", (long long)P, C, B, f ? "active" : "dense", f ? fr[f] : 1.0,
               1e3 * best, t1 / best);
        fflush(stdout);
    }
    free(m);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc > 4 && !strcmp(argv[1], "bench")) return bench(atoll(argv[2]), atoi(argv[3]), atoi(argv[4]), argc > 5 ? atoi(argv[5]) : -1);
    if (argc > 3 && !strcmp(argv[1], "stats")) return stats(argv[2], atoi(argv[3]), argc > 4 ? atoll(argv[4]) : 256, argc > 5 ? atoi(argv[5]) : 16);
    if (argc > 9 && !strcmp(argv[1], "infer")) {
        int64_t box[6];
        for (int i = 0; i < 6; i++) box[i] = atoll(argv[4 + i]);
        return infer(argv[2], atoi(argv[3]), box, argc > 10 ? atoi(argv[10]) : 0, argc > 11 ? argv[11] : nullptr);
    }
    fprintf(stderr, "usage: sparsevol stats VOL LEVEL [tile] [threads] | infer VOL LEVEL z y x d h w [block] [outdir]\n");
    return 2;
}
