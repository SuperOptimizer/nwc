/* ink2d (lib/ink_ink2d.c). The net is Reader V3's (lib/ink_ink9um.c, tested against its authors' PyTorch code) without the convs'
   biases: with the same weights and those biases 0 the two give the same logits. The pipeline against its rule written down once
   more here; the reverse map, the views, a map from strips one window high; and the net's shape read from its file. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "jit.h"
#include "ink_int.h"
#include "nt_ink.h"

int ink_test_lossy_act(void);
void nwc_ckpt_meta_set(const char *k, const char *v);
static const int SMALL[8] = {4, 3, 6, 8, 12, 1, 2, 1};

static ink_model *shrunk(const char *id, int batch, ink_profile *p)
{
    *p = *ink_profile_find(id);
    p->arch = SMALL, p->tile = 64, p->stride = 32;
    ink_model *m = ink_model_open(p, nullptr, batch);
    if (m) ink_model_synth(m), ink_formats(m, "32bit");   /* (compared to 1e-5; the default's 16 bits: ink_ink2d_16) */
    return m;
}
static double apart(const float *a, const float *b, int64_t n)
{
    double w = 0;
    for (int64_t i = 0; i < n; i++) w = fmax(w, fabs((double)a[i] - b[i]));
    return w;
}
static int said(const char *what, double d, double tol)
{
    printf("  %-34s max |d| %.2e%s\n", what, d, d <= tol ? "" : "  FAIL");
    return !(d <= tol);
}
/* the name in Reader V3's net of our tensor nm (ns stages) */
static void name9(const char *nm, int ns, char *o, size_t cap)
{
    int s, b, k;
    char t[64], u[64];
    if (sscanf(nm, "stem.%d.%63s", &s, t) == 2) snprintf(o, cap, "depth_fusion.features.%d.%s", 3 * s + (t[0] == 'n'), strchr(t, '.') + 1);
    else if (!strncmp(nm, "depth.", 6)) snprintf(o, cap, "depth_fusion.attention_logits.%s", nm + 6);
    else if (!strncmp(nm, "flat.", 5)) snprintf(o, cap, "network.shared_encoder.stem.convs.0.%s", nm + 5);
    else if (sscanf(nm, "down.%d.%d.%4[a-z]%d.%63s", &s, &b, t, &k, u) == 5) snprintf(o, cap, "network.shared_encoder.stages.%d.blocks.%d.conv%d.%s.%s", s, b, k, t, u);
    else if (sscanf(nm, "down.%d.%d.%4[a-z]_skip.%63s", &s, &b, t, u) == 4) snprintf(o, cap, "network.shared_encoder.stages.%d.blocks.%d.skip.%d.%s.%s", s, b, s > 0, t, u);
    else if (sscanf(nm, "up.%d.shuffle.%63s", &s, u) == 2) snprintf(o, cap, "network.shared_decoder.transpconvs.%d.%s", ns - 2 - s, u);
    else if (sscanf(nm, "up.%d.%63s", &s, u) == 2) snprintf(o, cap, "network.shared_decoder.stages.%d.convs.0.%s", ns - 2 - s, u);
    else snprintf(o, cap, "network.task_heads.ink.%s", nm + 5);
}
static int as_reader_v3(ink_model *m)
{
    ink_profile q;
    ink_model *r = shrunk("ink_9um@reader-v3", 2, &q);
    if (!r) return 1;
    nt a[256], b[256];
    const char *na[256], *nb[256];
    char want[200];
    ink_use(m);
    const int n = ink_reg_params(a, na);
    ink_use(r);
    const int k = ink_reg_params(b, nb);
    int hit = 0, bad = 0;
    for (int j = 0; j < k; j++) {
        const int64_t c = nt_numel(b[j]);
        float *v = calloc((size_t)c, sizeof(float));
        for (int i = 0; i < n; i++) {
            name9(na[i], SMALL[1], want, sizeof want);
            if (strcmp(want, nb[j])) continue;
            float *u = malloc(sizeof(float) * (size_t)c);
            if (nt_numel(a[i]) != c) { bad = 1; free(u); break; }
            nt_param_get(a[i], u);
            if (strstr(want, "transpconvs")) {   /* [4 F][C] here, [C][F][2][2] there */
                const int64_t C = nt_dim(b[j], 0), F4 = c / C;
                for (int64_t x = 0; x < C; x++) for (int64_t y = 0; y < F4; y++) v[x * F4 + y] = u[y * C + x];
            } else memcpy(v, u, sizeof(float) * (size_t)c);
            free(u), hit++;
            break;
        }
        nt_param_set(b[j], v);
        free(v);
    }
    const int64_t T = 64, t = 17 * T * T;
    float *x = malloc(sizeof(float) * (size_t)(2 * t)), *y = malloc(sizeof(float) * (size_t)(2 * T * T)), *z = malloc(sizeof(float) * (size_t)(2 * T * T));
    for (int64_t i = 0; i < 2 * t; i++) x[i] = (float)ink_synth("x", i);
    ink_run_tiles(m, x, 2, y), ink_run_tiles(r, x, 2, z);
    if (hit != n || bad) printf("  %d of %d tensors found in Reader V3's net\n", hit, n), bad = 1;
    bad |= said("Reader V3's net, biases 0", apart(y, z, 2 * T * T), 1e-5);
    free(x), free(y), free(z);
    return bad;
}
static float logit(float p) { return logf(p / (1 - p)); }
static int pipeline(ink_model *m)
{
    enum { D = 20, H = 100, W = 130, T = 64, ND = 17, S = 128, R = 160 };
    static const int ys[3] = {0, 32, 36}, xs[4] = {0, 32, 64, 66};
    int bad = 0;
    uint8_t *v = malloc(D * S * R), *u = malloc(D * S * R), *ok = malloc(S * R);
    float *f = malloc(sizeof(float) * S * R), *r = malloc(sizeof(float) * S * R), *g = malloc(sizeof(float) * S * R);
    float *num = calloc(S * R, sizeof(float)), *den = calloc(S * R, sizeof(float));
    for (int64_t i = 0; i < D * H * W; i++) v[i] = i % W < 40 || i % (H * W) == 60 * W + 100 ? 0 : (uint8_t)(1 + floor(ink_synth("vol", i) * 255));
    const int64_t n = ink_infer(m, v, D, H, W, INK_BOTH, f, r, ok);
    /* the rule: windows at ys, xs; the logits' mean with a Hann window + .001; 0 where nothing was scanned */
    float *x = malloc(sizeof(float) * ND * T * T), *y = malloc(sizeof(float) * T * T);
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 4; b++) {
            bad |= ink_prepare_tile(m, v, D, H, W, INK_FORWARD, ys[a], xs[b], x) != 1;
            ink_run_tiles(m, x, 1, y);
            for (int i = 0; i < T; i++)
                for (int j = 0; j < T; j++) {
                    const double wi = pow(sin(M_PI * (i + .5) / T), 2) * pow(sin(M_PI * (j + .5) / T), 2) + 1e-3;
                    num[(ys[a] + i) * W + xs[b] + j] += (float)wi * logit(y[i * T + j]), den[(ys[a] + i) * W + xs[b] + j] += (float)wi;
                }
        }
    for (int i = 0; i < H * W; i++) g[i] = i % W < 40 || i == 60 * W + 100 ? 0 : 1 / (1 + expf(-num[i] / den[i])), bad |= ok[i] != (g[i] > 0);
    bad |= n != 24 || said("map by the rule", apart(f, g, H * W), 2e-5);
    float lo = 1, hi = 0;
    for (int i = 0; i < H * W; i++) if (ok[i]) lo = fminf(lo, f[i]), hi = fmaxf(hi, f[i]);
    printf("  (the map from %.3f to %.3f)\n", lo, hi), bad |= hi - lo < .1f;
    /* one tile's scaling: the median 0, the clipped ends */
    ink_prepare_tile(m, v, D, H, W, INK_REVERSE, 36, 66, x);
    float *x2 = malloc(sizeof(float) * ND * T * T);
    for (int z = 0; z < D; z++) memcpy(u + z * H * W, v + (D - (z ? z : D)) * H * W, H * W);   /* (the middle of D even layers is D / 2) */
    ink_prepare_tile(m, u, D, H, W, INK_FORWARD, 36, 66, x2);
    bad |= said("tile, the layers turned round", apart(x, x2, ND * T * T), 0);
    ink_infer(m, u, D, H, W, INK_FORWARD, g, nullptr, nullptr);
    bad |= said("reverse map", apart(r, g, H * W), 1e-5);
    /* strips one window high, their sums added */
    memset(num, 0, sizeof(float) * S * R), memset(den, 0, sizeof(float) * S * R);
    for (int a = 0; a < 3; a++) {
        for (int z = 0; z < D; z++) memcpy(u + z * T * W, v + (z * H + ys[a]) * W, T * W);
        ink_set_sums(num + ys[a] * W, den + ys[a] * W);
        ink_infer(m, u, D, T, W, INK_FORWARD, g, nullptr, nullptr);
    }
    ink_set_sums(nullptr, nullptr);
    for (int i = 0; i < H * W; i++) g[i] = ok[i] ? 1 / (1 + expf(-num[i] / den[i])) : 0;
    bad |= said("strips one window high", apart(f, g, H * W), 1e-5);
    /* the views: the mean of the logits of the maps of the turned and mirrored volume, whose windows lie alike from both ends */
    for (int64_t i = 0; i < D * S * R; i++) v[i] = (uint8_t)(1 + floor(ink_synth("v2", i) * 255));
    memset(num, 0, sizeof(float) * S * R);
    for (int k = 0; k < 8; k++) {
        const int h = k & 4 ? R : S, w = k & 4 ? S : R;
        for (int pass = 0; pass < 2; pass++) {
            for (int z = 0; z < (pass ? 1 : D); z++)
                for (int i = 0; i < S; i++)
                    for (int j = 0; j < R; j++) {
                        const int p = k & 4 ? j : i, q = k & 4 ? i : j, o = (k & 2 ? h - 1 - p : p) * w + (k & 1 ? w - 1 - q : q);
                        if (pass) num[i * R + j] += logit(g[o]);
                        else u[z * S * R + o] = v[(z * S + i) * R + j];
                    }
            if (!pass) ink_infer(m, u, D, h, w, INK_FORWARD, g, nullptr, nullptr);
        }
        if (k != 1 && k != 3 && k != 7) continue;
        char what[40];
        snprintf(what, sizeof what, "%d views", k + 1);
        bad |= ink_set_views(m, k + 1);
        ink_infer(m, v, D, S, R, INK_FORWARD, f, nullptr, nullptr);
        bad |= ink_set_views(m, 1);
        for (int i = 0; i < S * R; i++) r[i] = 1 / (1 + expf(-num[i] / (float)(k + 1)));
        bad |= said(what, apart(f, r, S * R), 2e-5);
    }
    bad |= ink_set_views(m, 3) != -1;
    free(v), free(u), free(ok), free(f), free(r), free(g), free(num), free(den), free(x), free(y), free(x2);
    return bad;
}
static int from_file(void)   /* a net of another shape than the profile's, saved and opened by its metadata; without it: refused */
{
    const char *path = "ink2d_t.safetensors";
    ink_profile p;
    ink_model *m = shrunk("ink2d@small-2.8m", 1, &p);
    if (!m) return 1;
    const int64_t T = 64;
    float *x = malloc(sizeof(float) * (size_t)(17 * T * T)), *y = malloc(sizeof(float) * (size_t)(T * T)), *z = calloc((size_t)(T * T), sizeof(float));
    for (int64_t i = 0; i < 17 * T * T; i++) x[i] = (float)ink_synth("x", i);
    ink_run_tiles(m, x, 1, y);
    int bad = nt_save_safetensors(path);
    ink_model_free(m);
    p.arch = nullptr;
    printf("  (a message about a file without its shape:) "), fflush(stdout);
    m = ink_model_open(&p, path, 1), bad |= m != nullptr;
    printf("\n");
    p.arch = SMALL, m = ink_model_open(&p, nullptr, 1), ink_model_synth(m), ink_formats(m, "32bit");
    nwc_ckpt_meta_set("net", "4/6,8,12/1,2,1"), nwc_ckpt_meta_set("depth", "17"), nwc_ckpt_meta_set("tile", "64");
    bad |= nt_save_safetensors(path);
    nwc_ckpt_meta_set("net", nullptr), nwc_ckpt_meta_set("depth", nullptr), nwc_ckpt_meta_set("tile", nullptr);
    ink_model_free(m);
    p.arch = nullptr;
    if ((m = ink_model_open(&p, path, 1))) {
        ink_formats(m, "32bit"), ink_run_tiles(m, x, 1, z);
        bad |= said("the net from its file", apart(y, z, T * T), 0);
        ink_model_free(m);
    } else bad = 1;
    remove(path);
    free(x), free(y), free(z);
    return bad;
}
static int test_ink_ink2d(void)
{
    if (ink_test_lossy_act()) return NWC_SKIP;
    ink_profile p;
    ink_model *m = shrunk("ink2d@small-2.8m", 2, &p);
    if (!m) return 1;
    int bad = pipeline(m) | as_reader_v3(m);
    ink_model_free(m);   /* (both) */
    bad |= from_file();
    m = ink_model_open(ink_profile_find("ink2d@small-2.8m"), nullptr, 1);
    if (!m) return 1;
    printf("  the full net: %lld parameters\n", (long long)ink_model_nparams(m));
    bad |= ink_model_nparams(m) / 10000 != 281;
    ink_model_free(m);
    return bad;
}
NWC_TEST_F(ink_ink2d, NWC_T_PLAIN);   /* (exact to ~1e-5: run in f32 under every mode) */

/* the default's 16 bits between the layers against 32, on a card (the processor computes in f32 either way): the whole net, one window */
static int test_ink_ink2d_16(void)
{
    if (nwc_backend() != BK_GPU) return printf("  no GPU\n"), NWC_SKIP;
    const char *was = getenv("NWC_GEMM");
    char keep[32] = "";
    if (was) snprintf(keep, sizeof keep, "%s", was);
    setenv("NWC_GEMM", "bf16", 1);   /* (products in 16 bits, as outside the tests: the maps between the layers follow only then) */
    const int64_t T = 256;
    float *x = malloc(sizeof(float) * (size_t)(17 * T * T)), *y[2];
    for (int64_t i = 0; i < 17 * T * T; i++) x[i] = (float)ink_synth("x", i);
    for (int k = 0; k < 2; k++) {
        ink_model *m = ink_model_open(ink_profile_find("ink2d@small-2.8m"), nullptr, 1);
        ink_model_synth(m), ink_formats(m, k ? "16bit" : "32bit");
        ink_run_tiles(m, x, 1, y[k] = malloc(sizeof(float) * (size_t)(T * T)));
        ink_model_free(m);
    }
    double top = 0;
    for (int64_t i = 0; i < T * T; i++) top = fmax(top, fabs(y[0][i]));
    was ? setenv("NWC_GEMM", keep, 1) : unsetenv("NWC_GEMM");
    const double d = apart(y[0], y[1], T * T) / top;
    const int bad = said("16 bits, of the largest logit", d, .1) | !(d > 0);   /* (.04 on an RTX 5080, random weights; 0: they were the same step) */
    free(x), free(y[0]), free(y[1]);
    return bad;
}
NWC_TEST(ink_ink2d_16);
