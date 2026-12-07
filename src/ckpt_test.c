/* Checkpoint round trips on the reference / CPU: nwc format, safetensors, and training resumed from a checkpoint. */
#include <stdio.h>
#include <string.h>
#include "nwc.h"

#define DIR "/tmp/claude-1000/s/360740074051/scratchpad/"

static float pv(nt p, int i) { float d[64]; nt_param_get(p, d); return d[i]; }

static int roundtrip(int st)
{
    nt a = nt_param("a", 2, (int64_t[]){2, 3}), s = nt_state("s", 1, (int64_t[]){4});
    const float av[6] = {1, -2, 3.5f, 4, 5, -6}, sv[4] = {.1f, .2f, .3f, .4f}, z[6] = {0};
    nt_param_set(a, av), nt_param_set(s, sv);
    const char *path = st ? DIR "ckpt_t.safetensors" : DIR "ckpt_t.nwck";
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
NWC_TEST(ckpt_nwc);
static int test_ckpt_safetensors(void) { return roundtrip(1); }
NWC_TEST(ckpt_safetensors);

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

/* train, save, take the next loss, train on, restore: the next loss repeats (opt.t is host state, set back by hand) */
static int test_ckpt_resume(void)
{
    const float x[8] = {1, 0, 0, 1, 1, 1, -1, 2}, y[4] = {1, 2, 3, 3};
    nt W = nt_param("W", 2, (int64_t[]){2, 1}), b = nt_param("b", 1, (int64_t[]){1});
    nt_param_set(W, (float[]){0.3f, -0.2f});
    nt ps[2] = {W, b};
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, 2, ps);
    o.lr = 0.05;
    for (int i = 0; i < 5; i++) step_loss(W, b, &o, x, y);
    const char *path = DIR "ckpt_resume.nwck";
    if (nt_save(path)) return 1;
    const int64_t t = o.t;
    const double next = step_loss(W, b, &o, x, y);
    for (int i = 0; i < 3; i++) step_loss(W, b, &o, x, y);
    if (nt_load(path)) return 1;
    o.t = t;
    const double again = step_loss(W, b, &o, x, y);
    printf("  next loss %.9g, after restore %.9g\n", next, again);
    nt_opt_free(&o);
    nt_free_all();
    return next != again;
}
NWC_TEST(ckpt_resume);

/* a name the program does not have is skipped (shape mismatches are nwc_fail, which exits) */
static int test_ckpt_unknown(void)
{
    nt_param("a", 1, (int64_t[]){3});
    const char *path = DIR "ckpt_unk.nwck";
    if (nt_save(path)) return 1;
    nt_free_all();
    nt_param("other", 1, (int64_t[]){3});
    const int r = nt_load(path);
    nt_free_all();
    return r || nt_load(DIR "does_not_exist") != -1;
}
NWC_TEST(ckpt_unknown);
