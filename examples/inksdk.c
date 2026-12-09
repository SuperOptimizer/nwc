/* inksdk: the ink models of LimeGS/ink-sdk (include/nt_ink.h, lib/ink*.c) on a surface volume, matched against the SDK.

     build/examples/inksdk list
     build/examples/inksdk run PROFILE [options]
       --models DIR        the SDK's models directory (`ink-sdk fetch --models-dir DIR`); the profile's checkpoint in it
       --ckpt PATH         a checkpoint instead (none: random weights)
       --vol FILE D H W    the surface volume, raw uint8 [D][H][W] at the profile's scale
       --zarr PATH --box Z0 Y0 X0 D H W   or a box of a zarr array (local, uint8)
       --dir f|r|b         directions (default the profile's)
       --batch N           tiles a step (default the profile's)
       --out DIR           forward.f32 / reverse.f32 / mean.f32 / valid.u8 ([H][W])
       --ref DIR           compare with DIR's forward.f32 / reverse.f32 (the SDK's maps, tools: inksdk_ref.py)
       --tiles DIR         instead of the pipeline: the net on DIR/tiles_x.f32 ([n][depth][tile][tile], prepared) against
                           DIR/tiles_y.f32 ([n][tile][tile] probabilities)
       --bench N           run the pipeline N more times, report the fastest */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nt.h"
#include "nt_data.h"
#include "nt_ink.h"

static void *readall(const char *path, int64_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = malloc((size_t)n + 1);
    if (fread(p, 1, (size_t)n, f) != (size_t)n) { fclose(f), free(p); return nullptr; }
    fclose(f);
    *len = n;
    return p;
}
static void writef(const char *dir, const char *name, const void *p, size_t n)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, 1, n, f) != n) fprintf(stderr, "inksdk: cannot write %s\n", path);
    if (f) fclose(f);
}
/* max / mean |a - b| and the Pearson correlation over the pixels where either is nonzero */
static void compare(const char *what, const float *a, const float *b, int64_t n)
{
    double mx = 0, sum = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    int64_t k = 0, bad = 0;
    for (int64_t i = 0; i < n; i++) {
        const double d = fabs((double)a[i] - b[i]);
        if (!(d == d)) { bad++; continue; }
        mx = fmax(mx, d), sum += d;
        if (a[i] == 0 && b[i] == 0) continue;
        sa += a[i], sb += b[i], saa += (double)a[i] * a[i], sbb += (double)b[i] * b[i], sab += (double)a[i] * b[i], k++;
    }
    const double c = k ? (sab - sa * sb / k) / sqrt(fmax(saa - sa * sa / k, 1e-30) * fmax(sbb - sb * sb / k, 1e-30)) : 0;
    printf("inksdk: %-8s max |d| %.3g  mean |d| %.3g  corr %.6f  (%lld px%s)\n", what, mx, sum / (double)n, c, (long long)n,
           bad ? ", NaN" : "");
}

int main(int argc, char **argv)
{
    if (argc < 2 || (!strcmp(argv[1], "run") && argc < 3)) {
        fprintf(stderr, "usage: inksdk list | run PROFILE [--models DIR | --ckpt PATH] (--vol F D H W | --zarr P --box z y x d h w)\n"
                        "       [--dir f|r|b] [--batch N] [--out DIR] [--ref DIR] [--tiles DIR] [--bench N]\n");
        return 2;
    }
    if (!strcmp(argv[1], "list")) {
        for (int i = 0; i < ink_nprofiles; i++) {
            const ink_profile *p = &ink_profiles[i];
            printf("%-40s %-12s %5.2f um  depth %2d  tile %3d  stride %3d  %s\n", p->id, ink_family_name(p->fam), p->um, p->depth, p->tile,
                   p->stride, p->ckpt);
        }
        return 0;
    }
    const ink_profile *p = ink_profile_find(argv[2]);
    if (!p) { fprintf(stderr, "inksdk: unknown profile %s (inksdk list)\n", argv[2]); return 2; }
    const char *models = nullptr, *ckpt = nullptr, *volf = nullptr, *zarr = nullptr, *out = nullptr, *ref = nullptr, *tiles = nullptr;
    int64_t D = 0, H = 0, W = 0, box[6] = {0};
    int dir = p->direction, batch = 0, bench = 0;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--models") && i + 1 < argc) models = argv[++i];
        else if (!strcmp(argv[i], "--ckpt") && i + 1 < argc) ckpt = argv[++i];
        else if (!strcmp(argv[i], "--vol") && i + 4 < argc) volf = argv[++i], D = atoll(argv[++i]), H = atoll(argv[++i]), W = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--zarr") && i + 1 < argc) zarr = argv[++i];
        else if (!strcmp(argv[i], "--box") && i + 6 < argc)
            for (int k = 0; k < 6; k++) box[k] = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--dir") && i + 1 < argc) {
            const char c = argv[++i][0];
            dir = c == 'f' ? INK_FORWARD : c == 'r' ? INK_REVERSE : INK_BOTH;
        } else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--ref") && i + 1 < argc) ref = argv[++i];
        else if (!strcmp(argv[i], "--tiles") && i + 1 < argc) tiles = argv[++i];
        else if (!strcmp(argv[i], "--bench") && i + 1 < argc) bench = atoi(argv[++i]);
        else { fprintf(stderr, "inksdk: unknown option %s\n", argv[i]); return 2; }
    }
    char cpath[1024];
    if (!ckpt && models) snprintf(cpath, sizeof cpath, "%s/%s", models, p->ckpt), ckpt = cpath;
    if (ckpt && !strcmp(ckpt, "none")) ckpt = nullptr;
    const double t0 = ink_now();
    ink_model *m = ink_model_open(p, ckpt, batch);
    if (!m) return 1;
    printf("inksdk: %s (%s), %.1fM parameters, batch %d, %s in %.1f s\n", p->id, ink_family_name(p->fam), (double)ink_model_nparams(m) / 1e6,
           ink_model_batch(m), ckpt ? ckpt : "random weights", ink_now() - t0);

    if (tiles) {   /* the net alone on the reference's prepared tiles */
        char px[1024], py[1024];
        snprintf(px, sizeof px, "%s/tiles_x.f32", tiles), snprintf(py, sizeof py, "%s/tiles_y.f32", tiles);
        int64_t lx = 0, ly = 0;
        float *x = readall(px, &lx), *y = readall(py, &ly);
        if (!x || !y) { fprintf(stderr, "inksdk: cannot read %s / %s\n", px, py); return 1; }
        const int64_t tv = (int64_t)p->depth * p->tile * p->tile, to = (int64_t)p->tile * p->tile, n = lx / 4 / tv;
        if (ly / 4 != n * to) { fprintf(stderr, "inksdk: %lld tiles in, %lld out\n", (long long)n, (long long)(ly / 4 / to)); return 1; }
        float *o = malloc(sizeof(float) * (size_t)(n * to));
        ink_run_tiles(m, x, n, o);
        compare("tiles", o, y, n * to);
        if (out) writef(out, "tiles_nwc.f32", o, sizeof(float) * (size_t)(n * to));
        ink_model_free(m);
        return 0;
    }

    uint8_t *vol = nullptr;
    if (volf) {
        int64_t len = 0;
        vol = readall(volf, &len);
        if (!vol || len != D * H * W) { fprintf(stderr, "inksdk: %s: %lld bytes, not %lld x %lld x %lld\n", volf, (long long)len, (long long)D, (long long)H, (long long)W); return 1; }
    } else if (zarr) {
        nt_arr *a = nt_arr_open(zarr);
        if (!a) { fprintf(stderr, "inksdk: cannot open %s\n", zarr); return 1; }
        D = box[3], H = box[4], W = box[5];
        vol = malloc((size_t)(D * H * W));
        if (nt_arr_read(a, box, NT_D_U8, vol)) { fprintf(stderr, "inksdk: cannot read the box of %s\n", zarr); return 1; }
        nt_arr_close(a);
    } else {
        fprintf(stderr, "inksdk: no volume (--vol or --zarr)\n");
        return 2;
    }
    float *fwd = calloc((size_t)(H * W), sizeof(float)), *rev = calloc((size_t)(H * W), sizeof(float));
    uint8_t *valid = calloc((size_t)(H * W), 1);
    int64_t n = ink_infer(m, vol, D, H, W, dir, fwd, rev, valid);
    if (n < 0) return 1;
    ink_stats s = ink_last_stats();
    printf("inksdk: %lld x %lld x %lld, %lld tiles in %lld steps: %.2f s (steps %.2f s, host %.2f s)\n", (long long)D, (long long)H, (long long)W,
           (long long)s.tiles, (long long)s.steps, s.step_s + s.host_s, s.step_s, s.host_s);
    double best = 1e30;
    for (int b = 0; b < bench; b++) {
        ink_infer(m, vol, D, H, W, dir, fwd, rev, valid);
        s = ink_last_stats();
        best = fmin(best, s.step_s + s.host_s);
    }
    if (bench) printf("inksdk: bench %s: fastest of %d %.3f s (%.1f tiles/s)\n", p->id, bench, best, (double)s.tiles / best);
    float *mean = malloc(sizeof(float) * (size_t)(H * W));
    for (int64_t i = 0; i < H * W; i++) mean[i] = (fwd[i] + rev[i]) / 2;
    if (out) {
        if (dir & 1) writef(out, "forward.f32", fwd, sizeof(float) * (size_t)(H * W));
        if (dir & 2) writef(out, "reverse.f32", rev, sizeof(float) * (size_t)(H * W));
        if (dir == INK_BOTH) writef(out, "mean.f32", mean, sizeof(float) * (size_t)(H * W));
        writef(out, "valid.u8", valid, (size_t)(H * W));
    }
    if (ref)
        for (int d = 1; d <= 2; d++) {
            if (!(dir & d)) continue;
            char path[1024];
            snprintf(path, sizeof path, "%s/%s.f32", ref, d == 1 ? "forward" : "reverse");
            int64_t len = 0;
            float *r = readall(path, &len);
            if (!r || len != 4 * H * W) { fprintf(stderr, "inksdk: no reference %s\n", path); continue; }
            compare(d == 1 ? "forward" : "reverse", d == 1 ? fwd : rev, r, H * W);
            free(r);
        }
    ink_model_free(m);
    return 0;
}
