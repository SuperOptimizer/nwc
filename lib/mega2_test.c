/* mega2 (lib/mega2.c) on the backend under test against the double reference (ref.c): a small instance - 3 levels 8 16 24,
   one attention block of 4 heads of 6 (RoPE over a 2^3 grid), SwiGLU 32, 8 outputs, P8, two samples - its heads, its
   level-5 tokens and every parameter's gradient of an MSE, every parameter drawn normal (the zero-initialised projections too,
   so that the attention block counts). Then the parameter names and count of the default (6-level) net. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "jit.h"
#include "nt_mega2.h"

typedef struct { nt p[256]; char name[256][48]; int n, k; } m2ps;
static nt tpar(void *ctx, const char *name, int rank, const int64_t *shape, int init, double a)
{
    (void)init, (void)a;
    m2ps *s = ctx;
    if (s->k < s->n) return s->p[s->k++];
    nt p = nt_param(name, rank, shape);
    nt_init_normal(p, 0.3, (uint64_t)(s->n + 1));
    snprintf(s->name[s->n], sizeof s->name[0], "%s", name);
    s->p[s->n++] = p, s->k++;
    return p;
}
static nt cpar(void *ctx, const char *name, int rank, const int64_t *shape, int init, double a)   /* (counts only) */
{
    (void)name, (void)init, (void)a;
    int64_t *n = ctx, m = 1;
    for (int i = 0; i < rank; i++) m *= shape[i];
    n[0] += m, n[1]++;
    return nt_param(name, rank, shape);
}
static int test_mega2_ref(void)
{
    enum { B = 2, P = 8, NO = B * 8 * P * P * P, NT_ = B * 8 * 24 };
    static float x[B * P * P * P], t[NO], y[2][NO], tok[2][NT_], *g[2];
    for (int i = 0; i < B * P * P * P; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    for (int i = 0; i < NO; i++) t[i] = (float)cos(i * 0.13);
    nt_mega2_cfg c;
    nt_mega2_defaults(&c);
    c.levels = 3, c.w[0] = 8, c.w[1] = 16, c.w[2] = 24, c.blocks = 1, c.heads = 4, c.mlp = 32;
    const int bk = nwc_backend_default();
    int64_t np = 0;
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? bk : BK_REF);
        static m2ps s;
        memset(&s, 0, sizeof s);
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, (int64_t[]){B, 1, P, P, P}, x), T = nt_input(NT_F32, 5, (int64_t[]){B, 8, P, P, P}, t);
        nt_mega2_out o;
        nt Y = nt_mega2_forward(&c, X, &o, tpar, &s);
        nt gr[256];
        nt_grad(nt_mean_all(nt_square(nt_sub(Y, T))), s.n, s.p, gr);
        if (!pass) {
            np = 0;
            for (int i = 0; i < s.n; i++) np += nt_numel(s.p[i]);
            g[0] = malloc(sizeof(float) * (size_t)np), g[1] = malloc(sizeof(float) * (size_t)np);
        }
        nt_out(Y, y[pass]), nt_out(o.tok, tok[pass]);
        int64_t off = 0;
        for (int i = 0; i < s.n; i++) nt_out(gr[i], g[pass] + off), off += nt_numel(s.p[i]);
        nt_step_end();
        nt_free_all();
    }
    nwc_set_backend(bk);
    double ey = 0, et = 0, eg = 0, gs = 0;
    for (int i = 0; i < NO; i++) ey = fmax(ey, fabs(y[0][i] - y[1][i]) / (1 + fabs(y[0][i])));
    for (int i = 0; i < NT_; i++) et = fmax(et, fabs(tok[0][i] - tok[1][i]) / (1 + fabs(tok[0][i])));
    for (int64_t i = 0; i < np; i++) gs = fmax(gs, fabs(g[0][i]));
    for (int64_t i = 0; i < np; i++) eg = fmax(eg, fabs(g[0][i] - g[1][i]) / (gs + 1e-30));
    printf("  heads max rel %.1e, tokens %.1e, gradients (of the largest, %.2g) %.1e over %lld values\n", ey, et, gs, eg, (long long)np);
    free(g[0]), free(g[1]);
    /* the default net's parameters: names in the documented order, 22.2M counting the head */
    int64_t cnt[2] = {0, 0};
    nwc_set_backend(BK_CPU);
    nt_step_begin();
    nt_mega2_defaults(&c);
    static float x32[32 * 32 * 32];
    nt X = nt_input(NT_F32, 5, (int64_t[]){1, 1, 32, 32, 32}, x32);
    (void)nt_mega2_forward(&c, X, nullptr, cpar, cnt);
    nt_step_end();
    nt_free_all();
    nwc_set_backend(bk);
    printf("  the default net: %lld parameters in %lld tensors\n", (long long)cnt[0], (long long)cnt[1]);
    return !(ey < 1e-4 && et < 1e-4 && eg < 1e-3) || cnt[1] != 6 * 8 + 5 * 4 + 5 * 8 + 4 * 14 + 2;
}
NWC_TEST_F(mega2_ref, NWC_T_QUICK | NWC_T_PLAIN);

/* MEGA2_SLAB (lib/mega2.c enc0_slab, dec0_slab): level 0's encoder and decoder per z-slab against a reference built from whole
   tensors - the encoder's first conv over the whole input and the upsample of the whole level-1 output, each slab's planes of them
   cut and normalised by themselves, the rest of the slab (the encoder's second conv, the decoder's convs, the head) on its padded
   planes: the heads equal (slices of the same sums in the same order: CPU). Level 1 is the model's own (o.lv[1]) */
static nt pn(m2ps *s, const char *n)
{
    for (int i = 0; i < s->n; i++)
        if (!strcmp(s->name[i], n)) return s->p[i];
    return nullptr;
}
static nt cbt(m2ps *s, nt x, const char *pre, const int *pd, int norm)   /* conv + bias, GroupNorm(8) + SiLU (norm) */
{
    char n[48];
    snprintf(n, sizeof n, "%s.w", pre);
    nt w = pn(s, n);
    snprintf(n, sizeof n, "%s.b", pre);
    const int64_t co = nt_dim(w, 0);
    nt y = nt_add(nt_conv(x, w, nullptr, pd, nullptr, 1), nt_reshape(pn(s, n), 5, (int64_t[]){1, co, 1, 1, 1}));
    if (!norm) return y;
    char g[48], b[48];
    snprintf(g, sizeof g, "%.*s.n%c.g", (int)(strlen(pre) - 3), pre, pre[strlen(pre) - 1]), snprintf(b, sizeof b, "%.*s.n%c.b", (int)(strlen(pre) - 3), pre, pre[strlen(pre) - 1]);
    return nt_silu(nt_group_norm(y, co < 8 ? (int)co : 8, pn(s, g), pn(s, b), 1e-5));
}
static nt zs(nt x, int64_t a, int64_t b)
{
    return nt_slice(x, (int64_t[]){0, 0, a, 0, 0}, (int64_t[]){nt_dim(x, 0), nt_dim(x, 1), b, nt_dim(x, 3), nt_dim(x, 4)});
}
static int slab_case(int aj)   /* (aj: MEGA2_ADDJOIN's join) */
{
    enum { P = 16, S = 4, NO = 8 * P * P * P };
    enum { N1 = 16 * (P / 2) * (P / 2) * (P / 2) };
    static float x[P * P * P], y[2][NO], d1[2][N1];
    for (int i = 0; i < P * P * P; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    nt_mega2_cfg c;
    nt_mega2_defaults(&c);
    c.levels = 3, c.w[0] = 8, c.w[1] = 16, c.w[2] = 24, c.blocks = 1, c.heads = 4, c.mlp = 32, c.slab = S, c.addjoin = aj;
    static m2ps s;
    memset(&s, 0, sizeof s);
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, x);
    nt_mega2_out o;
    nt Y = nt_mega2_forward(&c, X, &o, tpar, &s);
    const int pd1[3] = {1, 1, 1}, pd0[3] = {0, 1, 1};
    nt e1 = cbt(&s, X, "enc.0.c1", pd1, 0), u = nt_upsample_linear(aj ? cbt(&s, o.lv[1], "dec.0.p", (int[]){0, 0, 0}, 0) : o.lv[1], (int64_t[]){P, P, P}, 0), ys[P / S], cs[P / S];
    for (int k = 0; k < P / S; k++) {   /* (slab k: its skip planes [za, zb), from the first conv's [ya, yb)) */
        const int64_t a = k * S, b = a + S, a1 = a ? a - 1 : 0, b1 = b < P ? b + 1 : P, za = a1 ? a1 - 1 : 0, zb = b1 < P ? b1 + 1 : P;
        const int64_t ya = za ? za - 1 : 0, yb = zb < P ? zb + 1 : P;
        nt r = nt_silu(nt_group_norm(zs(e1, ya, yb), 8, pn(&s, "enc.0.n1.g"), pn(&s, "enc.0.n1.b"), 1e-5));
        nt sk = cbt(&s, nt_pad(r, (int64_t[]){0, 0, za == 0, 0, 0}, (int64_t[]){0, 0, zb == P, 0, 0}), "enc.0.c2", pd0, 1);
        nt c1 = aj ? nt_add(zs(u, za, zb), sk) : nt_concat(2, (nt[]){zs(u, za, zb), sk}, 1);
        c1 = cbt(&s, nt_pad(c1, (int64_t[]){0, 0, a1 == 0, 0, 0}, (int64_t[]){0, 0, b1 == P, 0, 0}), "dec.0.c1", pd0, 1);
        c1 = nt_pad(c1, (int64_t[]){0, 0, a == 0, 0, 0}, (int64_t[]){0, 0, b == P, 0, 0});
        ys[k] = cbt(&s, cbt(&s, c1, "dec.0.c2", pd0, 1), "head", (int[]){0, 0, 0}, 0);
        cs[k] = nt_conv(nt_pad(zs(sk, a ? a - 1 - za : 0, b - za), (int64_t[]){0, 0, a == 0, 0, 0}, (int64_t[]){0, 0, 0, 0, 0}),
                        pn(&s, "down.1.c0.w"), (int[]){2, 2, 2}, pd0, nullptr, 1);   /* (its planes [a - 1, b): the halo plane its own) */
    }
    nt D1 = nt_add(nt_concat(P / S, cs, 2), nt_reshape(pn(&s, "down.1.c0.b"), 5, (int64_t[]){1, 16, 1, 1, 1}));
    D1 = nt_silu(nt_group_norm(D1, 8, pn(&s, "down.1.n0.g"), pn(&s, "down.1.n0.b"), 1e-5));   /* (normalised whole) */
    nt R = nt_concat(P / S, ys, 2);
    nt_out(Y, y[0]), nt_out(R, y[1]), nt_out(o.down1, d1[0]), nt_out(D1, d1[1]);
    nt_step_end();
    nt_free_all();
    double e = 0, m = 0;
    for (int i = 0; i < NO; i++) e = fmax(e, fabs(y[0][i] - y[1][i])), m = fmax(m, fabs(y[1][i]));
    double ed = 0, md = 0;
    for (int i = 0; i < N1; i++) ed = fmax(ed, fabs(d1[0][i] - d1[1][i])), md = fmax(md, fabs(d1[1][i]));
    printf("  %s join, %d slabs of %d planes: heads max difference %.2g (of %.2g), level 1's input %.2g (of %.2g)\n", aj ? "additive" : "concat", P / S, S, e, m, ed, md);
    return !(e <= 1e-5 * m) || !(m > 0) || !(ed <= 1e-5 * md) || !(md > 0);
}
static int test_mega2_slab(void) { return slab_case(0) | slab_case(1); }
NWC_TEST_F(mega2_slab, NWC_T_QUICK | NWC_T_PLAIN);
/* emit.c qst_v32 on writers with an operand read under a select on the position (NWC_QST_V32_CAT: not checked where it is not
   read, its vector from a clamped block) against the tile writers (NWC_QST_V32=0), bit for bit: mega2 as the example trains it
   (widths 32 32 64 96 128 384, CSCALE) at P32 with MEGA2_SLAB=4 - its slabs' zero-padded planes, the plane past an operand's end
   clamped; the 8 slabs' concat at full resolution and NWC_STAGE_PART's concats of channel blocks, their arms gathered
   (NWC_QST_V32_GATHER) - under the S1 student's "train:* 88484", one AdamW step: the loss and every updated parameter */
#include <unistd.h>
extern int nwc_v32cat_n, nwc_v32gather_n, nwc_v32hoist_n;
static int test_mega2_v32cat(void)
{
    if (nwc_backend_default() != BK_GPU || !nwc_gpu_has(GPU_MXMMA)) return printf("  skipped: no GPU with the block-scaled mma\n"), NWC_SKIP;
    /* (NWC_GRAPHOPT off: its rewrites are chosen by the kernels' costs, which the writer's form changes - another graph) */
    char go[16] = "";
    if (getenv("NWC_GRAPHOPT")) snprintf(go, sizeof go, "%s", getenv("NWC_GRAPHOPT"));
    setenv("NWC_GRAPHOPT", "0", 1);
    enum { P = 32, NO = 8 * P * P * P };
    static float x[P * P * P], t[NO], *w[3];
    float l[3] = {0};
    for (int i = 0; i < P * P * P; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    for (int i = 0; i < NO; i++) t[i] = (float)cos(i * 0.13);
    char sf[] = "/tmp/nwc-m2cat-XXXXXX";
    const int fd = mkstemp(sf);
    if (fd < 0 || write(fd, "train:* 88484\n", 14) != 14) return printf("  FAIL: temp file\n"), 1;
    close(fd);
    int64_t np = 0;
    int ncat[3] = {0}, ngat[3] = {0}, nhst[3] = {0};
    for (int m = 0; m < 3; m++) {   /* (m 0: the tile writers; 1: v32, gathered; 2: those quantizing before encoding, nwc_q8_requant) */
        setenv("MEGA2_SLAB", "4", 1), setenv("MEGA2_WIDTHS", "32,32,64,96,128,384", 1), setenv("MEGA2_CSCALE", "1", 1);
        setenv("NWC_PREC", "auto", 1), setenv("NWC_PREC_SET", sf, 1), setenv("NWC_STAGE_PART", "1", 1);   /* (the student's staged parts: its
                                                                                                         concats of channel blocks gathered) */
        if (!m) setenv("NWC_QST_V32", "0", 1);
        nwc_q8_requant = m == 2;
        nwc_jit_reset();
        nwc_set_backend(BK_GPU);
        const int n0 = nwc_v32cat_n, g0 = nwc_v32gather_n, h0 = nwc_v32hoist_n;
        nt_mega2_cfg c;
        nt_mega2_defaults(&c);
        static m2ps s;
        memset(&s, 0, sizeof s);
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, x), T = nt_input(NT_F32, 5, (int64_t[]){1, 8, P, P, P}, t);
        nt Y = nt_mega2_forward(&c, X, nullptr, tpar, &s);
        nt gr[256], L = nt_mse(nt_sigmoid(Y), T);
        nt_opt o = {0};
        nt_opt_init(&o, NT_ADAMW, s.n, s.p);
        nt_grad(L, s.n, s.p, gr);
        if (!m) {
            np = 0;
            for (int i = 0; i < s.n; i++) np += nt_numel(s.p[i]);
            for (int j = 0; j < 3; j++) w[j] = malloc(sizeof(float) * (size_t)np);
        }
        nt_out(L, &l[m]);   /* (the heads and gradients not outputs: as the example trains, their formats the set's) */
        nt_opt_step(&o, gr);
        nt_step_end();
        int64_t off = 0;
        for (int i = 0; i < s.n; i++) nt_read(s.p[i], w[m] + off), off += nt_numel(s.p[i]);
        nt_opt_free(&o);
        nt_free_all();
        ncat[m] = nwc_v32cat_n - n0, ngat[m] = nwc_v32gather_n - g0, nhst[m] = nwc_v32hoist_n - h0;
        unsetenv("MEGA2_SLAB"), unsetenv("MEGA2_WIDTHS"), unsetenv("MEGA2_CSCALE"), unsetenv("NWC_PREC_SET"), setenv("NWC_PREC", "f32", 1), unsetenv("NWC_QST_V32"), unsetenv("NWC_STAGE_PART");
    }
    nwc_q8_requant = 0;
    unlink(sf);
    if (*go) setenv("NWC_GRAPHOPT", go, 1);
    else unsetenv("NWC_GRAPHOPT");
    nwc_jit_reset();
    int64_t nw = 0, nq = 0;
    for (int64_t i = 0; i < np; i++) nw += memcmp(&w[0][i], &w[1][i], sizeof(float)) != 0, nq += memcmp(&w[2][i], &w[1][i], sizeof(float)) != 0;
    const int bad = memcmp(&l[0], &l[1], sizeof(float)) || memcmp(&l[2], &l[1], sizeof(float)) || nw || nq || !ncat[1] || !ngat[1] || !nhst[1];
    printf("  v32 writers with an operand read under a select: %d, a slab concat's arms gathered: %d, per-channel operands read once: %d; against the tile writers': loss %.9g / %.9g, "
           "updated parameters differing %lld of %lld; against quantize-then-encode: loss %.9g, %lld differing%s\n", ncat[1], ngat[1], nhst[1], l[0], l[1],
           (long long)nw, (long long)np, l[2], (long long)nq, bad ? " FAIL" : "");
    for (int m = 0; m < 3; m++) free(w[m]);
    return bad;
}
NWC_TEST_F(mega2_v32cat, NWC_T_HW | NWC_T_PLAIN);
