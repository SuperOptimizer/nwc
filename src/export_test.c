/* nt_export_c (export.c): small nets exported as one C file, compiled by every C compiler of others found on the machine (and by
   mcc), run in an empty directory with an empty environment, and compared with the JIT (the CPU within CPU_TOL, and with the
   reference too; the GPU bit for bit).
   NWC_EXPORT_CC: a compiler to use beside those found, as a command that is given `net.c -o net.exe` and the libraries. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include "jit.h"
#include "nt_data.h"

/* set before the first result was seen: the largest error over the largest value */
#define CPU_TOL 1e-5

static int have_gpu(void)
{
    const char *mcuda_backend(void);
    int n = 0;
    return !strcmp(mcuda_backend(), "gpu") && !cudaGetDeviceCount(&n) && n > 0;
}
static int sh(const char *cmd) { return system(cmd); }

/* ---- the nets ---- */
enum { CH = 8 };
static nt W[8], G[4], P[12];
static nt conv(nt x, nt w, int s)
{
    const int k = (int)nt_dim(w, 2), p[3] = {k / 2, k / 2, k / 2}, st[3] = {s, s, s};
    return nt_conv(x, w, st, p, nullptr, 1);
}
static nt block(nt x, nt w, int s, int i) { return nt_silu(nt_group_norm(conv(x, w, s), 2, G[i], nullptr, 1e-5)); }
typedef struct { float *x[4]; float *out[2]; int32_t *ids; int net; } ctx;
static void step(void *v)
{
    ctx *c = v;
    nt_step_begin();
    if (c->net == 0) {   /* a U-Net: strided conv, pooling, both upsamplings, group norm, a sum over the volume */
        nt x = nt_input(NT_F32, 5, (int64_t[]){1, 1, 16, 24, 20}, c->x[0]);
        nt_name(x, "volume");
        nt a = block(x, W[0], 1, 0), b = block(a, W[2], 2, 1), d = nt_max_pool(b, (int[]){2, 2, 2}, nullptr, nullptr);
        d = nt_gelu(conv(d, W[3], 1));
        nt u = nt_relu(conv(nt_concat(2, (nt[]){nt_upsample_nearest(d, (int[]){2, 2, 2}), b}, 1), W[4], 1));
        u = nt_upsample_linear(u, (int64_t[]){16, 24, 20}, 0);
        nt y = nt_sigmoid(conv(nt_concat(2, (nt[]){u, a}, 1), W[5], 1)), m = nt_mean(y, 0x1c, 0);
        nt_name(y, "ink"), nt_name(m, "mean");
        nt_out(y, c->out[0]), nt_out(m, c->out[1]);
    } else {             /* a transformer: ids through a table, positions fixed in the file, attention, an MLP, a softmax */
        const int64_t S = 48, C = 32;
        nt ids = nt_input(NT_I32, 2, (int64_t[]){2, S}, c->ids), pos = nt_input(NT_F32, 2, (int64_t[]){S, C}, c->x[1]);
        nt_name(ids, "tokens"), nt_name(pos, "positions");
        nt off = nt_reshape(nt_mul(nt_arange(C), nt_full(NT_I32, 1, (int64_t[]){C}, 1)), 3, (int64_t[]){1, 1, C});
        nt ix = nt_add(nt_mul(nt_reshape(ids, 3, (int64_t[]){2, S, 1}), nt_full(NT_I32, 3, (int64_t[]){1, 1, 1}, (double)C)), off);
        nt h = nt_add(nt_gather(P[0], ix), pos), n = nt_layer_norm(h, P[1], P[2], 1e-6);
        nt a = nt_attention(nt_matmul(n, P[3]), nt_matmul(n, P[4]), nt_matmul(n, P[5]), nullptr);
        h = nt_add(h, nt_matmul(a, P[6]));
        h = nt_add(h, nt_linear(nt_gelu_erf(nt_linear(nt_layer_norm(h, P[1], P[2], 1e-6), P[7], P[8])), P[9], nullptr));
        nt y = nt_softmax(nt_matmul(h, P[10]), 2);
        nt_name(y, "probabilities");
        nt_out(y, c->out[0]);
    }
    nt_step_end();
}
static nt par(const char *name, int rank, const int64_t *s, double std, int seed)
{
    nt p = nt_param(name, rank, s);
    nt_init_normal(p, std, (uint64_t)seed);
    return p;
}
static void params(int net)
{
    if (net == 0) {
        const int64_t s[6][5] = {{CH, 1, 3, 3, 3}, {0}, {CH, CH, 3, 3, 3}, {CH, CH, 3, 3, 3}, {CH, 2 * CH, 3, 3, 3}, {2, 2 * CH, 3, 3, 3}};
        for (int i = 0; i < 6; i++) {
            char nm[40];
            if (i == 1) continue;
            snprintf(nm, sizeof nm, "enc.%d.conv \"w\"", i);   /* (a name that needs escaping) */
            W[i] = nt_param(nm, 5, s[i]), nt_init_he(W[i], s[i][1] * 27, 7 + i);
        }
        for (int i = 0; i < 2; i++) {
            char nm[16];
            snprintf(nm, sizeof nm, "norm%d", i);
            G[i] = par(nm, 1, (int64_t[]){CH}, 1, 40 + i);
        }
        return;
    }
    const int64_t C = 32;
    P[0] = par("table", 2, (int64_t[]){100, C}, 1, 1), P[1] = par("ln.g", 1, &C, 1, 2), P[2] = par("ln.b", 1, &C, .1, 3);
    for (int i = 3; i < 7; i++) {
        char nm[16];
        snprintf(nm, sizeof nm, "att%d", i);
        P[i] = par(nm, 2, (int64_t[]){C, C}, .2, i + 1);
    }
    P[7] = par("up", 2, (int64_t[]){C, 64}, .2, 21), P[8] = par("up.b", 1, (int64_t[]){64}, .1, 22), P[9] = par("down", 2, (int64_t[]){64, C}, .2, 23);
    P[10] = par("head", 2, (int64_t[]){C, 10}, .3, 24);
}

/* ---- the compilers ---- */
static int first(const char *cmd, char *o, size_t n)   /* the first line it prints */
{
    FILE *f = popen(cmd, "r");
    const int ok = f && fgets(o, (int)n, f) != nullptr;
    if (f) pclose(f);
    if (ok) o[strcspn(o, "\r\n")] = 0;
    return ok && *o;
}
typedef struct { char name[40], cmd[900]; int foreign; } comp;
static int compilers(comp *v, const char *dir)
{
    int n = 0;
    const int win =
#ifdef __mcc_windows__
        1;
#else
        0;
#endif
    const char *flags = "-O2 -w", *libs = win ? "" : "-lm -ldl -lpthread", *own = getenv("NWC_EXPORT_CC");
    if (own && *own) snprintf(v[n].name, sizeof v[n].name, "NWC_EXPORT_CC"), snprintf(v[n].cmd, sizeof v[n].cmd, "%s net.c -o net.exe %s", own, libs), v[n++].foreign = 1;
    for (int i = 0; i < 2; i++) {
        const char *c = i ? "clang" : "gcc";
        char t[200];
        snprintf(t, sizeof t, "%s --version >/dev/null 2>&1", c);
        if (sh(t)) continue;
        snprintf(v[n].name, sizeof v[n].name, "%s", c), snprintf(v[n].cmd, sizeof v[n].cmd, "%s %s net.c -o net.exe %s", c, flags, libs), v[n++].foreign = 1;
    }
    if (win) {
        char g[600], p[700];
        if (first("ls -d C:/Program?Files/Microsoft?Visual?Studio/*/*/VC/Tools/Llvm/x64/bin/clang.exe 2>/dev/null", g, sizeof g))
            snprintf(v[n].name, sizeof v[n].name, "Visual Studio's clang"), snprintf(v[n].cmd, sizeof v[n].cmd, "\"%s\" %s net.c -o net.exe", g, flags), v[n++].foreign = 1;
        if (first("ls -d C:/Program?Files/Microsoft?Visual?Studio/*/*/VC/Auxiliary/Build/vcvars64.bat 2>/dev/null", g, sizeof g)) {
            snprintf(p, sizeof p, "%s/cl.bat", dir);
            FILE *f = fopen(p, "wb");
            if (f) {
                fprintf(f, "@call \"%s\" >nul 2>nul\r\n@cl /nologo /O2 /std:c11 /W0 /arch:AVX2 net.c /Fe:net.exe\r\n", g);
                fclose(f);
                snprintf(v[n].name, sizeof v[n].name, "MSVC"), snprintf(v[n].cmd, sizeof v[n].cmd, "MSYS2_ARG_CONV_EXCL='*' cmd.exe /d /c '.\\cl.bat'"), v[n++].foreign = 1;
            }
        }
    }
    snprintf(v[n].name, sizeof v[n].name, "mcc"), snprintf(v[n].cmd, sizeof v[n].cmd, "\"%s\" -O2 net.c -o net.exe %s", nwc_mcc_path(), libs), v[n++].foreign = 0;
    return n;
}
static int write_file(const char *dir, const char *name, const void *d, size_t n)
{
    char p[700];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "wb");
    const int ok = f && fwrite(d, 1, n, f) == n;
    return !f || fclose(f) || !ok;
}
static float *read_file(const char *dir, const char *name, size_t n)
{
    char p[700];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    float *d = malloc(n + 1);
    const int ok = f && fread(d, 1, n + 1, f) == n;
    if (f) fclose(f);
    return ok ? d : (free(d), nullptr);
}
static double err(const float *a, const float *b, int64_t n)
{
    double e = 0, m = 0;
    for (int64_t i = 0; i < n; i++) m = fmax(m, fabs(b[i])), e = isnan(a[i]) || isnan(b[i]) ? 1e30 : fmax(e, fabs((double)a[i] - b[i]));
    return e / (m + 1e-30);
}

static void show(const char *dir, const char *log)
{
    char cmd[800];
    fflush(stdout);
    snprintf(cmd, sizeof cmd, "tail -n 12 '%s/%s'", dir, log);
    sh(cmd);
}

static int one(int net, int embed)
{
    const char *tmp = getenv("TMPDIR");
    char dir[600], path[700], cmd[3000];
    snprintf(dir, sizeof dir, "%s/nwc_export_test_XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) return printf("  no temporary directory\n"), 1;
    ctx c = {.net = net};
    const int64_t nin = 16 * 24 * 20, nout[2] = {net ? 2 * 48 * 10 : 2 * nin, net ? 0 : 2};
    float *ref[2], *jit[2][2];   /* [cpu, gpu][output] */
    c.x[0] = malloc((size_t)nin * 4), c.x[1] = malloc(48 * 32 * 4), c.ids = malloc(96 * 4);
    for (int64_t i = 0; i < nin; i++) c.x[0][i] = (float)(sin((double)i * 0.731) + 0.5 * cos((double)i * 0.0137));
    for (int i = 0; i < 48 * 32; i++) c.x[1][i] = (float)cos(i * 0.37);
    for (int i = 0; i < 96; i++) c.ids[i] = i * 37 % 100;
    params(net);
    const int gpu = have_gpu(), bks[3] = {BK_REF, BK_CPU, BK_GPU};
    for (int b = 0; b < 2 + gpu; b++) {
        float **o = b ? jit[b - 1] : ref;
        for (int j = 0; j < 2; j++) c.out[j] = o[j] = calloc((size_t)nout[j] + 1, 4);
        nwc_set_backend(bks[b]);
        step(&c);
    }
    nwc_set_backend(gpu ? BK_GPU : BK_CPU);
    float *scratch[2] = {calloc((size_t)nout[0] + 1, 4), calloc((size_t)nout[1] + 1, 4)};
    c.out[0] = scratch[0], c.out[1] = scratch[1];
    snprintf(path, sizeof path, "%s/net.c", dir);
    int bad = nt_export_c(path, &(nt_export_opts){.name = net ? "words" : "ink", .step = step, .ctx = &c, .embed = embed, .license = "none */ (a test)",
                                                  .fixed = net ? (const char *const[]){"positions", nullptr} : nullptr}) != 0;
    if (bad) printf("  export failed\n");
    const char *outn[2] = {net ? "probabilities" : "ink", "mean"};
    const int no = net ? 1 : 2;
    bad |= net ? write_file(dir, "in.raw", c.ids, 96 * 4) : write_file(dir, "in.raw", c.x[0], (size_t)nin * 4);
    comp cc[8];
    const int ncc = bad ? 0 : compilers(cc, dir);
    int foreign = 0;
    for (int i = 0; i < ncc && !bad; i++) {
        foreign += cc[i].foreign;
        snprintf(cmd, sizeof cmd, "cd '%s' && rm -rf run net.exe && mkdir run && %s > build.log 2>&1 && mv net.exe %s run/", dir, cc[i].cmd, embed ? "" : "net.safetensors");
        if (sh(cmd)) { printf("  %s does not compile it:\n", cc[i].name), show(dir, "build.log"), bad = 1; break; }
        for (int b = 0; b < 1 + gpu && !bad; b++) {
            /* (an empty environment; what Windows itself needs aside) */
            snprintf(cmd, sizeof cmd, "cd '%s/run' && env -i ./net.exe run %s --device %s --in %s=../in.raw --out %s=o0 %s --bench 3 > log 2>&1", dir, embed ? "" : "--weights net.safetensors",
                     b ? "gpu" : "cpu:5", net ? "tokens" : "volume", outn[0], net ? "" : "--out mean=o1");
            if (sh(cmd)) { printf("  built by %s it does not run on the %s:\n", cc[i].name, b ? "GPU" : "CPU"), show(dir, "run/log"), bad = 1; break; }
            for (int j = 0; j < no; j++) {
                float *o = read_file(dir, j ? "run/o1" : "run/o0", (size_t)nout[j] * 4);
                if (!o) { printf("  no output '%s'\n", outn[j]), bad = 1; continue; }
                const double e = err(o, jit[b][j], nout[j]), er = err(o, ref[j], nout[j]);
                const int no_ = b ? memcmp(o, jit[b][j], (size_t)nout[j] * 4) != 0 : !(e <= CPU_TOL) || !(er <= CPU_TOL);
                if (b) printf("  %-22s gpu %-14s %s (error to the JIT %.1e, to the reference %.1e)\n", cc[i].name, outn[j], no_ ? "FAIL: not the JIT's bits" : "the JIT's bits", e, er);
                else printf("  %-22s cpu %-14s error to the JIT %.1e, to the reference %.1e%s\n", cc[i].name, outn[j], e, er, no_ ? " FAIL" : "");
                bad |= no_;
                free(o);
            }
        }
        if (!embed) snprintf(cmd, sizeof cmd, "mv '%s/run/net.safetensors' '%s/'", dir, dir), bad |= sh(cmd) != 0;
    }
    if (!bad && !foreign) printf("  no gcc, clang or MSVC found: mcc's build only (NWC_EXPORT_CC names one)\n");
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", dir), sh(cmd);
    nt_free_all();
    nwc_set_backend(nwc_backend_default());
    return bad;
}
static int test_export_unet(void) { return one(0, 0); }
NWC_TEST_F(export_unet, NWC_T_PLAIN);
static int test_export_words(void) { return one(1, 1); }
NWC_TEST_F(export_words, NWC_T_PLAIN);

/* what is not exported is refused, and no file left */
static int test_export_refused(void)
{
    const char *tmp = getenv("TMPDIR");
    char path[600];
    int bad = 0;
    snprintf(path, sizeof path, "%s/nwc_export_refused_%d.c", tmp && *tmp ? tmp : "/tmp", (int)getpid());
    nwc_set_backend(BK_CPU);
    nt p = nt_param("p", 1, (int64_t[]){4});
    float o[8], d[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    for (int k = 0; k < 4; k++) {
        const char *const why[4] = {"a step that trains", "two shapes", "no step", "a bad name"};
        nt_freeze_begin();
        for (int s = 0; s < (k == 1 ? 2 : k == 2 ? 0 : 1); s++) {
            nt_step_begin();
            nt x = nt_input(NT_F32, 1, (int64_t[]){s ? 1 : 4}, d);
            nt_name(x, "x");
            nt y = nt_mul(x, p);
            nt_out(y, o);
            if (k == 0) nt_assign(p, nt_adds(p, 1));
            nt_step_end();
        }
        const int r = nt_export_c(path, &(nt_export_opts){.name = k == 3 ? "3d-net" : "net"});
        if (!r || !access(path, F_OK)) printf("  %s was exported\n", why[k]), bad = 1;
        unlink(path);
    }
    nt_free_all();
    nwc_set_backend(nwc_backend_default());
    return bad;
}
NWC_TEST_F(export_refused, NWC_T_QUICK);
