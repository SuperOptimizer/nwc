/* Frozen programs (freeze.c): a run's programs written out, built with mcc alone (make in the written directory) and run without
   the compiler: the tiled volume inference over zarr, and training steps from a checkpoint, equal to the JIT run on the same backend. */
#include <ftw.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "jit.h"
#include "nt_data.h"

static int env_backend(void)
{
    nwc_set_backend(nwc_backend_default());
    return nwc_backend();
}
static int rm_cb(const char *p, const struct stat *st, int flag, struct FTW *w)
{
    (void)st, (void)flag, (void)w;
    return remove(p);
}
static void rmtree(const char *d) { nftw(d, rm_cb, 16, FTW_DEPTH | FTW_PHYS); }
static int sh(const char *fmt, const char *a, const char *b)
{
    char cmd[3000];
    snprintf(cmd, sizeof cmd, fmt, a, b);
    return system(cmd);
}

/* ---- volume: a small U-Net (conv, stride-2 conv, max pool, nearest and trilinear up, concat), two output channels ---- */
enum { CH = 4 };
static nt W[6];
static nt conv(nt x, nt w, int s)
{
    const int k = (int)nt_dim(w, 2), p[3] = {k / 2, k / 2, k / 2}, st[3] = {s, s, s};
    return nt_conv(x, w, st, p, nullptr, 1);
}
static nt unet(void *ctx, nt x)
{
    (void)ctx;
    nt a = nt_relu(conv(x, W[0], 1)), b = nt_relu(conv(a, W[2], 2)), c = nt_max_pool(b, (int[]){2, 2, 2}, nullptr, nullptr);
    c = nt_relu(conv(c, W[3], 1));
    nt u = nt_upsample_nearest(c, (int[]){2, 2, 2});
    u = nt_relu(conv(nt_concat(2, (nt[]){u, b}, 1), W[4], 1));
    nt v = nt_upsample_linear(u, (int64_t[]){nt_dim(a, 2), nt_dim(a, 3), nt_dim(a, 4)}, 0);
    return conv(nt_concat(2, (nt[]){v, a}, 1), W[5], 1);
}

static int test_freeze_volume(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    char dir[] = "/tmp/nwc_freeze_XXXXXX", fdir[100], zin[100], zout[100];
    if (!mkdtemp(dir)) return 1;
    snprintf(fdir, sizeof fdir, "%s/frozen", dir), snprintf(zin, sizeof zin, "%s/in", dir), snprintf(zout, sizeof zout, "%s/out", dir);
    const int64_t sh_[6][5] = {{CH, 1, 3, 3, 3}, {2, CH, 3, 3, 3}, {CH, CH, 3, 3, 3}, {CH, CH, 3, 3, 3}, {CH, 2 * CH, 3, 3, 3}, {2, 2 * CH, 3, 3, 3}};
    for (int i = 0; i < 6; i++) {
        char nm[32];
        snprintf(nm, sizeof nm, "fz_w%d", i);
        W[i] = nt_param(nm, 5, sh_[i]);
        nt_init_he(W[i], sh_[i][1] * 27, 7 + i);
    }
    const int64_t s[3] = {40, 48, 36}, V = s[0] * s[1] * s[2];
    float *v = malloc((size_t)V * sizeof *v), *got = malloc((size_t)(2 * V) * sizeof *got), *fz = malloc((size_t)(2 * V) * sizeof *fz);
    for (int64_t i = 0; i < V; i++) v[i] = (float)(sin(i * 0.731) + 0.5 * cos(i * 0.0137));
    nt_vol_opts o = {.cin = 1, .src = v, .shape = {s[0], s[1], s[2]}, .dst = got, .tile = {24, 24, 32}, .blend = NT_BLEND_GAUSS, .overlap = 0.25};
    nt_freeze_begin();
    int bad = nt_infer_volume(unet, nullptr, &o) != 0;
    bad |= nt_freeze_write(fdir, &(nt_freeze_opts){.volume = &o}) != 0;
    bad |= nt_zarr_write(zin, s, (int64_t[]){16, 16, 16}, v) != 0;
    if (!bad) bad |= sh("make -s -C %s > %s/build.log 2>&1", fdir, dir) != 0;
    if (!bad) bad |= sh("%s/prog volume --out %s >/dev/null 2>&1", fdir, zout) == 0;   /* (no input volumes given: usage error) */
    char cmd[400];
    snprintf(cmd, sizeof cmd, "%s/prog volume --out %s %s", fdir, zout, zin);
    if (!bad) bad |= system(cmd) != 0;
    double e = 1e30, m = 0;
    if (!bad) {
        for (int c = 0; c < 2; c++) {
            char p[140];
            snprintf(p, sizeof p, "%s/%d", zout, c);
            nt_arr *a = nt_arr_open(p);
            if (!a || nt_arr_read(a, (int64_t[]){0, 0, 0, s[0], s[1], s[2]}, NT_D_F32, fz + c * V)) return 1;
            nt_arr_close(a);
        }
        e = 0;
        for (int64_t i = 0; i < 2 * V; i++) m = fmax(m, fabs(got[i])), e = fmax(e, isnan(fz[i]) ? 1e30 : fabs(got[i] - fz[i]));
        e /= m + 1e-30;
    }
    printf("  frozen volume (%s): tile %lldx%lldx%lld, %lld tiles, gaussian blend: max rel diff to the JIT run %.1e\n", nwc_backend() == BK_GPU ? "gpu" : "cpu",
           (long long)o.tile_used[0], (long long)o.tile_used[1], (long long)o.tile_used[2], (long long)o.ntiles, e);
    bad |= !(e <= 1e-6) || o.ntiles < 4;
    if (bad) printf("  (kept: %s)\n", dir);
    else rmtree(dir);
    nt_free_all();
    free(v), free(got), free(fz);
    return bad;
}
NWC_TEST(freeze_volume);

/* ---- training: conv, group norm, relu, conv, mse, AdamW (or NorMuon: its Adam lr apart); three steps from a checkpoint ---- */
static int freeze_train(int kind)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    char dir[] = "/tmp/nwc_freeze_XXXXXX", fdir[100], init[100], fin[100], cmd[600], log[100];
    if (!mkdtemp(dir)) return 1;
    snprintf(fdir, sizeof fdir, "%s/frozen", dir), snprintf(init, sizeof init, "%s/init.nwc", dir), snprintf(fin, sizeof fin, "%s/final.nwc", dir);
    snprintf(log, sizeof log, "%s/train.log", dir);
    nt w1 = nt_param("tw1", 5, (int64_t[]){CH, 1, 3, 3, 3}), g1 = nt_param("tg1", 1, (int64_t[]){CH}), b1 = nt_param("tb1", 1, (int64_t[]){CH});
    nt w2 = nt_param("tw2", 5, (int64_t[]){1, CH, 3, 3, 3});
    nt_init_he(w1, 27, 1), nt_init_uniform(g1, 0.8, 1.2, 2), nt_init_he(w2, 27 * CH, 3);
    nt ps[4] = {w1, g1, b1, w2};
    nt_opt o;
    nt_opt_init(&o, kind, 4, ps);
    if (kind == NT_ADAMW) o.lr = 0.01, o.wd = 0.01;
    else o.lr = 0.02, o.adam_lr = 0.005;
    enum { N = 2, S = 8, V = N * S * S * S };
    float x[V], y[V];
    for (int i = 0; i < V; i++) x[i] = (float)sin(i * 0.37), y[i] = x[i] > 0.2f;
    int bad = nt_save_opt(init, &o) != 0;
    float loss[3];
    nt_freeze_begin();
    for (int step = 0; step < 3; step++) {
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, (int64_t[]){N, 1, S, S, S}, x), Y = nt_input(NT_F32, 5, (int64_t[]){N, 1, S, S, S}, y);
        nt_name(X, "x"), nt_name(Y, "y");
        nt h = nt_relu(nt_group_norm(conv(X, w1, 1), 2, g1, b1, 1e-5));
        nt l = nt_mse(conv(h, w2, 1), Y);
        nt_name(l, "loss");
        nt g[4];
        nt_grad(l, 4, ps, g);
        nt_opt_step(&o, g);
        nt_out(l, &loss[step]);
        nt_step_end();
    }
    bad |= nt_freeze_write(fdir, &(nt_freeze_opts){.opt = &o}) != 0;
    float *want[4];
    for (int i = 0; i < 4; i++) want[i] = malloc((size_t)nt_numel(ps[i]) * sizeof(float)), nt_param_get(ps[i], want[i]);
    if (!bad) bad |= sh("make -s -C %s > %s/build.log 2>&1", fdir, dir) != 0;
    snprintf(cmd, sizeof cmd, "%s/prog train --ckpt %s --steps 3 --save %s > %s", fdir, init, fin, log);
    if (!bad) bad |= system(cmd) != 0;
    double e = 1e30, ew = 1e30;
    if (!bad) {
        FILE *f = fopen(log, "r");
        int st;
        char nm[64];
        float v;
        e = 0;
        for (int i = 0; f && i < 3; i++) {
            if (fscanf(f, "step %d %63s %f\n", &st, nm, &v) != 3 || st != i || strcmp(nm, "loss")) e = 1e30;
            else e = fmax(e, fabs(v - loss[i]) / fabs(loss[i]));
        }
        if (f) fclose(f);
        /* the checkpoint it saved: the parameters after 3 steps */
        bad |= nt_load(fin) != 0;
        ew = 0;
        for (int i = 0; i < 4; i++) {
            float *g = malloc((size_t)nt_numel(ps[i]) * sizeof(float));
            nt_param_get(ps[i], g);
            double m = 0, d = 0;
            for (int64_t j = 0; j < nt_numel(ps[i]); j++) m = fmax(m, fabs(want[i][j])), d = fmax(d, fabs(g[j] - want[i][j]));
            ew = fmax(ew, d / (m + 1e-30));
            free(g);
        }
    }
    printf("  frozen training (%s, %s): losses %.6f %.6f %.6f, max rel diff of loss %.1e, of the parameters after 3 steps %.1e\n",
           kind == NT_ADAMW ? "adamw" : "normuon", nwc_backend() == BK_GPU ? "gpu" : "cpu", loss[0], loss[1], loss[2], e, ew);
    bad |= !(e <= 1e-5) || !(ew <= 1e-5) || !(loss[2] < loss[0]);   /* (it trains: under fp8 / mx4 too, once the conv's epilogue
                                                                       stopped reading the loss's scale before it was written) */
    if (bad) printf("  (kept: %s)\n", dir);
    else rmtree(dir);
    for (int i = 0; i < 4; i++) free(want[i]);
    nt_opt_free(&o);
    nt_free_all();
    return bad;
}
static int test_freeze_train(void) { return freeze_train(NT_ADAMW); }
NWC_TEST_F(freeze_train, NWC_T_QUICK);
static int test_freeze_train_normuon(void) { return freeze_train(NT_NORMUON); }
NWC_TEST_F(freeze_train_normuon, NWC_T_QUICK);

/* an nvfp4 GEMM: its operands' maxima are a kernel of their own before the rounding's (glaunch.aname). The frozen program and the
   exported C file (nt_export_c) both give the JIT run's bits */
const char *mcuda_backend(void);
static int test_freeze_nvfp4(void)
{
    if (strcmp(mcuda_backend(), "gpu") || !nwc_gpu_has(GPU_MXMMA)) return printf("  no GPU with block-scaled mma (sm_120)\n"), NWC_SKIP;
    enum { M = 200, K = 96, N = 72 };
    static float a[M * K], w[K * N], jit[M * N], got[M * N];
    char dir[] = "/tmp/nwc_freeze_XXXXXX", p[200], cmd[1600];
    if (!mkdtemp(dir)) return 1;
    for (int i = 0; i < M * K; i++) a[i] = (float)sin(i * 0.731) * (float)(1 + (i / K) % 5);
    for (int i = 0; i < K * N; i++) w[i] = (float)cos(i * 0.377) * 0.3f;
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_GEMM_MX", "n", 1);
    nwc_set_backend(BK_GPU);
    nwc_jit_reset();
    nt_freeze_begin();
    nt_step_begin();
    nt x = nt_input(NT_F32, 2, (int64_t[]){M, K}, a), y = nt_input(NT_F32, 2, (int64_t[]){K, N}, w), z = nt_matmul(x, y);
    nt_name(x, "a"), nt_name(y, "w"), nt_name(z, "y"), nt_out(z, jit);
    nt_step_end();
    int bad = 0;
    snprintf(p, sizeof p, "%s/net.c", dir);
    const int ex = nt_export_c(p, nullptr) != 0;
    snprintf(p, sizeof p, "%s/frozen", dir);
    bad |= ex | (nt_freeze_write(p, nullptr) != 0);
    unsetenv("NWC_GEMM"), unsetenv("NWC_GEMM_MX");
    const struct { const char *n; const float *d; size_t b; } in[2] = {{"a", a, sizeof a}, {"w", w, sizeof w}};
    for (int i = 0; i < 2; i++) {
        snprintf(p, sizeof p, "%s/%s", dir, in[i].n);
        FILE *f = fopen(p, "wb");
        bad |= !f || fwrite(in[i].d, 1, in[i].b, f) != in[i].b;
        if (f) fclose(f);
    }
    for (int k = 0; k < 2 && !bad; k++) {
        if (k) snprintf(cmd, sizeof cmd, "cd %s && '%s' -O2 net.c -o net.exe -lm -ldl -lpthread >b.log 2>&1 && ./net.exe run --device gpu --in a=a --in w=w --out y=o1 2>r.log", dir, nwc_mcc_path());
        else snprintf(cmd, sizeof cmd, "cd %s && make -s -C frozen >b.log 2>&1 && frozen/prog run --in a=a --in w=w --out y=o0 >r.log 2>&1", dir);
        if (system(cmd)) { printf("  the %s does not build and run\n", k ? "exported file" : "frozen program"), bad = 1; break; }
        snprintf(p, sizeof p, "%s/o%d", dir, k);
        FILE *f = fopen(p, "rb");
        bad |= !f || fread(got, 1, sizeof got, f) != sizeof got;
        if (f) fclose(f);
        double e = 0, m = 0;
        for (int i = 0; i < M * N; i++) m = fmax(m, fabs(jit[i])), e = isnan(got[i]) ? 1e30 : fmax(e, fabs(got[i] - jit[i]));
        const int same = !memcmp(got, jit, sizeof got);
        printf("  nvfp4 GEMM, %s: max rel diff to the JIT run %.1e %s\n", k ? "exported C file" : "frozen program", e / m, same ? "(the same bits)" : "FAIL");
        bad |= !same;
    }
    if (bad) printf("  (kept: %s)\n", dir);
    else rmtree(dir);
    nt_free_all();
    nwc_jit_reset();
    return bad;
}
NWC_TEST_F(freeze_nvfp4, NWC_T_PLAIN | NWC_T_HW);
