/* Checkpoint round trips on the reference / CPU: nwc format, safetensors, and training resumed from a checkpoint. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "nwc.h"

/* test files go in $TMPDIR (default /tmp) */
static const char *tpath(const char *name)
{
    static char buf[4][512];
    static int i;
    const char *d = getenv("TMPDIR");
    char *b = buf[i++ & 3];
    snprintf(b, sizeof buf[0], "%s/%s", d && *d ? d : "/tmp", name);
    return b;
}

static float pv(nt p, int i) { float d[64]; nt_param_get(p, d); return d[i]; }

static int roundtrip(int st)
{
    nt a = nt_param("a", 2, (int64_t[]){2, 3}), s = nt_state("s", 1, (int64_t[]){4});
    const float av[6] = {1, -2, 3.5f, 4, 5, -6}, sv[4] = {.1f, .2f, .3f, .4f}, z[6] = {0};
    nt_param_set(a, av), nt_param_set(s, sv);
    const char *path = tpath(st ? "ckpt_t.safetensors" : "ckpt_t.nwck");
    if (st ? nt_save_safetensors(path) : nt_save(path)) return 1;
    nt_param_set(a, z), nt_param_set(s, z);
    if (st ? nt_load_safetensors(path) : nt_load(path)) return 1;
    int bad = 0;
    for (int i = 0; i < 6; i++) bad |= pv(a, i) != av[i];
    for (int i = 0; i < 4; i++) bad |= pv(s, i) != sv[i];
    nt_free_all();
    return bad;
}
static int test_ckpt_nwc(void) { return roundtrip(0); }
NWC_TEST_F(ckpt_nwc, NWC_T_QUICK);
/* the compressed file (NWCKPTZ1) is what nt_save writes; an old plain one (NWC_CKPT_RAW=1 writes it) still loads; a large
   bf16-valued tensor compresses well below its f32 bytes (the shuffled zero low bytes) */
static int test_ckpt_compressed(void)
{
    enum { N = 1 << 16 };
    float *v = malloc(sizeof(float) * N), *w = malloc(sizeof(float) * N);
    for (int i = 0; i < N; i++) {
        float x = (float)((i * 2654435761u) % 10007) / 5003.f - 1.f;
        uint32_t u;
        memcpy(&u, &x, 4), u &= 0xffff0000u, memcpy(&x, &u, 4);   /* (bf16 values) */
        v[i] = x;
    }
    int bad = 0;
    for (int raw = 0; raw < 2; raw++) {
        nt a = nt_param("a", 1, (int64_t[]){N});
        nt_param_set(a, v);
        const char *path = tpath("ckpt_z.nwck");
        if (raw) setenv("NWC_CKPT_RAW", "1", 1);
        if (nt_save(path)) bad = 1;
        unsetenv("NWC_CKPT_RAW");
        FILE *f = fopen(path, "rb");
        char m[8] = {0};
        long sz = 0;
        if (f) bad |= fread(m, 1, 8, f) != 8, fseek(f, 0, SEEK_END), sz = ftell(f), fclose(f);
        const int z = !memcmp(m, "NWCKPTZ1", 8);
        if (z == raw) printf("  %s: the file is %scompressed\n", raw ? "NWC_CKPT_RAW=1" : "default", z ? "" : "not "), bad = 1;
        if (!raw && sz > (long)(sizeof(float) * N) * 6 / 10) printf("  compressed %ld bytes of %ld\n", sz, (long)(sizeof(float) * N)), bad = 1;
        memset(w, 0, sizeof(float) * N), nt_param_set(a, w);
        if (nt_load(path)) bad = 1;
        nt_param_get(a, w);
        bad |= memcmp(v, w, sizeof(float) * N) != 0;
        printf("  %s: %ld bytes for %ld\n", raw ? "plain" : "compressed", sz, (long)(sizeof(float) * N));
        nt_free_all();
    }
    free(v), free(w);
    return bad;
}
NWC_TEST_F(ckpt_compressed, NWC_T_QUICK);
/* a state whose tensors start at every place within a word (names of 1 to 4 letters), written a tensor at a time in the compressed
   form's transposed order: the file is what packing the whole blob gives, and its bytes come back; a save that cannot be written
   leaves the file before as it was (it is written beside it, then renamed) */
static int test_ckpt_pieces(void)
{
    enum { NP = 9 };
    static const char *const nm[NP] = {"a", "bc", "def", "ghij", "k", "lm", "n", "opq", "r"};
    static const int sz[NP] = {1, 7, 300, 1021, 2, 64, 5, 4096, 3};
    float v[4096], w[4096];
    nt a[NP];
    for (int p = 0; p < NP; p++) {
        a[p] = nt_param(nm[p], 1, (int64_t[]){sz[p]});
        for (int i = 0; i < sz[p]; i++) v[i] = (float)sin(i * 0.37 + p);
        nt_param_set(a[p], v);
    }
    int bad = 0;
    const char *path = tpath("ckpt_p.nwck");
    char part[1200];
    snprintf(part, sizeof part, "%s.part", path);
    for (int raw = 1; raw >= 0; raw--) {
        if (raw) setenv("NWC_CKPT_RAW", "1", 1);
        size_t n, z;
        void *b = nwc_ckpt_blob(nullptr, &n), *q = nwc_ckpt_pack(b, n, &z);
        uint8_t *g = malloc(z + 1);
        if (nt_save(path)) bad |= printf("  not saved\n");
        FILE *f = fopen(path, "rb");
        const size_t got = f ? fread(g, 1, z + 1, f) : 0;
        if (f) fclose(f);
        const int same = got == z && !memcmp(g, q, z), whole = !raw || (z == n && !memcmp(q, b, n));
        printf("  %s: %zu bytes, the file %s the packed blob\n", raw ? "plain" : "compressed", z, same && whole ? "is" : "is NOT");
        bad |= !same || !whole || !access(part, F_OK);
        free(b), free(q), free(g);
        unsetenv("NWC_CKPT_RAW");
    }
    memset(w, 0, sizeof w);
    mkdir(part, 0700);   /* (in the way of the next save) */
    for (int p = 0; p < NP; p++) nt_param_set(a[p], w);
    if (!nt_save(path)) bad |= printf("  a save that cannot be written says it was\n");
    rmdir(part);
    if (nt_load(path)) bad |= printf("  the file before is gone\n");
    for (int p = 0; p < NP; p++) {
        nt_param_get(a[p], w);
        for (int i = 0; i < sz[p]; i++) bad |= w[i] != (float)sin(i * 0.37 + p);
    }
    printf("  after a save that failed the checkpoint before it loads: %s\n", bad ? "NO" : "yes");
    nt_free_all();
    return bad;
}
NWC_TEST_F(ckpt_pieces, NWC_T_QUICK | NWC_T_PLAIN);
static int test_ckpt_safetensors(void) { return roundtrip(1); }
NWC_TEST_F(ckpt_safetensors, NWC_T_QUICK);

/* the training precision tag (nwc.prec.train): saved from NWC_ACT's training, read back by either format; a torch checkpoint
   or an untagged one is f32 */
static int test_ckpt_prec_tag(void)
{
    const char *o = getenv("NWC_ACT");
    char *keep = o ? strdup(o) : nullptr;
    int bad = 0;
    for (int st = 0; st < 2; st++) {
        nt a = nt_param("a", 1, (int64_t[]){4});
        const char *path = tpath(st ? "ckpt_p.safetensors" : "ckpt_p.nwck");
        setenv("NWC_ACT", "mx4", 1);
        bad |= st ? nt_save_safetensors(path) : nt_save(path);
        if (keep) setenv("NWC_ACT", keep, 1);
        else unsetenv("NWC_ACT");
        nwc_ckpt_loaded_prec(nullptr);
        bad |= st ? nt_load_safetensors(path) : nt_load(path);
        bad |= strcmp(nwc_ckpt_trained(), "mx4") != 0;
        nwc_ckpt_loaded_prec(nullptr);
        bad |= strcmp(nwc_ckpt_trained(), "f32") != 0;
        nt_free_all();
        (void)a;
    }
    free(keep);
    return bad;
}
NWC_TEST_F(ckpt_prec_tag, NWC_T_QUICK);

static double step_loss(nt W, nt b, nt_opt *o, const float *x, const float *y)
{
    float l;
    nt_step_begin();
    nt X = nt_input(NT_F32, 2, (int64_t[]){4, 2}, x), Y = nt_input(NT_F32, 2, (int64_t[]){4, 1}, y);
    nt loss = nt_mse(nt_linear(X, W, b), Y);
    nt ps[2] = {W, b}, g[2];
    nt_grad(loss, 2, ps, g);
    nt_opt_step(o, g);
    nt_out(loss, &l);
    nt_step_end();
    return l;
}

/* train, save (with the optimiser's step count and scalars), take the next loss, train on, restore: the next loss repeats
   with no fix-up of the optimiser. st selects safetensors over nwc format. */
static int resume(int st)
{
    const float x[8] = {1, 0, 0, 1, 1, 1, -1, 2}, y[4] = {1, 2, 3, 3};
    nt W = nt_param("W", 2, (int64_t[]){2, 1}), b = nt_param("b", 1, (int64_t[]){1});
    nt_param_set(W, (float[]){0.3f, -0.2f});
    nt ps[2] = {W, b};
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, 2, ps);
    o.lr = 0.05;
    for (int i = 0; i < 5; i++) step_loss(W, b, &o, x, y);
    const char *path = tpath(st ? "ckpt_resume.safetensors" : "ckpt_resume.nwck");
    if (st ? nt_save_safetensors_opt(path, &o) : nt_save_opt(path, &o)) return 1;
    const double next = step_loss(W, b, &o, x, y);
    for (int i = 0; i < 3; i++) step_loss(W, b, &o, x, y);
    o.lr = 0.5, o.beta1 = 0.1;   /* scrambled host state, to be restored from the file */
    if (st ? nt_load_safetensors_opt(path, &o) : nt_load_opt(path, &o)) return 1;
    const int restored = o.lr == 0.05 && o.beta1 == 0.9 && o.t == 5;
    const double again = step_loss(W, b, &o, x, y);
    printf("  next loss %.9g, after restore %.9g\n", next, again);
    nt_opt_free(&o);
    nt_free_all();
    return next != again || !restored;
}
static int test_ckpt_resume(void) { return resume(0); }
NWC_TEST_F(ckpt_resume, NWC_T_QUICK);
static int test_ckpt_resume_safetensors(void) { return resume(1); }
NWC_TEST_F(ckpt_resume_safetensors, NWC_T_QUICK);

/* a name the program does not have is skipped (shape mismatches are nwc_fail, which exits) */
static int test_ckpt_unknown(void)
{
    nt_param("a", 1, (int64_t[]){3});
    const char *path = tpath("ckpt_unk.nwck");
    if (nt_save(path)) return 1;
    nt_free_all();
    nt_param("other", 1, (int64_t[]){3});
    const int r = nt_load(path);
    nt_free_all();
    return r || nt_load(tpath("does_not_exist")) != -1;
}
NWC_TEST_F(ckpt_unknown, NWC_T_QUICK);
/* a state named ~ is scratch: neither saved nor missed at a load */
static int test_ckpt_scratch(void)
{
    nt a = nt_param("a", 1, (int64_t[]){2}), t = nt_state_dt("~t", NT_U8, 1, (int64_t[]){4096});
    nt_param_set(a, (float[]){1, 2});
    nt_step_begin(), nt_assign(t, nt_adds(nt_muls(nt_cast(nt_arange(4096), NT_F32), 0), 7)), nt_step_end();
    const char *path = tpath("ckpt_scr.nwck");
    if (nt_save(path)) return 1;
    nt_param_set(a, (float[]){0, 0});
    if (nt_load(path) || pv(a, 1) != 2) return 1;
    float s = 0;
    nt_step_begin(), nt_out(nt_sum_all(nt_cast(t, NT_F32)), &s), nt_step_end();
    nt_free_all();
    FILE *f = fopen(path, "rb");
    if (!f) return 1;
    char b[4096];
    const size_t n = fread(b, 1, sizeof b, f);
    fclose(f);
    for (size_t i = 0; i + 1 < n; i++) if (b[i] == '~' && b[i + 1] == 't') return 1;
    return s != 7 * 4096 || n > 2048;
}
NWC_TEST_F(ckpt_scratch, NWC_T_QUICK);
