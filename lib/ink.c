/* The ink models of LimeGS/ink-sdk (7a8c6c8): the profile table, the parameter registry, torch-layout layers and the tile
   runner shared by the families (lib/ink_<family>.c). */
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "ink_int.h"
#include "../src/jit.h"   /* nwc_gpu_has */

/* ---- the SDK's profiles (src/ink_sdk/profiles/NAME.toml): checkpoint path under the models directory, scale, depth, tile,
   stride, batch, direction, family variant ---- */
const ink_profile ink_profiles[] = {
    {"timesformer@gp-scroll1", INK_TIMESFORMER, "timesformer-gp-scroll1/model.safetensors", 7.91, 26, 64, 16, 16, INK_REVERSE, 8, 6},
    {"timesformer@large-scroll1", INK_TIMESFORMER, "timesformer-large-scroll1/model.safetensors", 7.91, 26, 64, 16, 16, INK_REVERSE, 16, 8},
    {"timesformer@scroll5", INK_TIMESFORMER, "timesformer-scroll5/model.ckpt", 7.91, 26, 64, 16, 16, INK_REVERSE, 8, 6},
    {"v8in@ink-8um-v8in", INK_V8IN, "ink-8um-v8in/model.safetensors", 8.64, 24, 64, 21, 8, INK_BOTH, 0, 0},
    {"v8in@jeff-0846a-sub8", INK_V8IN, "jeff-0846a-sub8/v8in/model.safetensors", 8.64, 24, 64, 21, 8, INK_BOTH, 0, 0},
    {"v8in@pherc0306b-ahn-s0", INK_V8IN, "pherc0306b-ink-ahn/checkpoints/hn4_s0_final/model.safetensors", 8.64, 24, 64, 21, 8, INK_BOTH, 0, 0},
    {"v8in@pherc0306b-ahn-s1", INK_V8IN, "pherc0306b-ink-ahn/checkpoints/hn4_s1_final/model.safetensors", 8.64, 24, 64, 21, 8, INK_BOTH, 0, 0},
    {"v8in@pherc0306b-ahn-s2", INK_V8IN, "pherc0306b-ink-ahn/checkpoints/hn4_s2_final/model.safetensors", 8.64, 24, 64, 21, 8, INK_BOTH, 0, 0},
    /* ink9um: tile and depth are the checkpoint config's crop_size (upstream infer.py's roi), stride round(tile / 2); argus's
       profiles say 256 but their crop_size is 384, which is what upstream runs */
    {"ink_9um@scrollprize-seed42-step75000", INK_INK9UM, "ink_9um/hybrid_3d2d-seed42/step-075000.pth", 9.6, 17, 128, 64, 1, INK_BOTH, 0, 0},
    {"ink_9um@scrollprize-seed43-step75000", INK_INK9UM, "ink_9um/hybrid_3d2d-seed43/step-075000.pth", 9.6, 17, 128, 64, 1, INK_BOTH, 0, 0},
    {"ink_9um@reader-v2-step040000", INK_INK9UM, "reader-v2/reader-v2-step040000.pth", 9.6, 17, 128, 64, 1, INK_BOTH, 0, 0},
    {"ink_9um@reader-v3", INK_INK9UM, "reader-v3/reader-v3.pth", 9.362, 17, 384, 192, 1, INK_BOTH, 0, 0},
    {"ink_9um@reader-v4", INK_INK9UM, "reader-v4/reader-v4.pth", 9.362, 17, 384, 192, 1, INK_BOTH, 0, 0},
    {"ink_9um@argus-v2", INK_INK9UM, "argus-v2/argus-v2.pth", 9.362, 17, 384, 192, 1, INK_BOTH, 0, 0},
    {"ink_9um@argus-v3", INK_INK9UM, "argus-v3/argus-v3.pth", 9.362, 17, 384, 192, 1, INK_BOTH, 0, 0},
    {"ink_9um@rectina-m4", INK_INK9UM, "rectina/m4/ckpt_020000.pth", 9.362, 17, 384, 192, 1, INK_BOTH, 0, 0},
    {"ink_9um@trace-v3b-step5000", INK_INK9UM, "trace/v3B_best.pth", 9.362, 17, 128, 64, 1, INK_BOTH, 0, 0},
    {"ink_9um@dense-native-step016000", INK_INK9UM, "ink9um-dense-native/dense_native-016000.pth", 9.362, 17, 128, 64, 1, INK_BOTH, 0, 0},
    {"ink_9um@jeff-0846a-sub8", INK_INK9UM, "jeff-0846a-sub8/readerv3_001000.pth", 9.362, 17, 384, 192, 1, INK_BOTH, 0, 0},
    {"studio@softloss-20261023", INK_STUDIO, "studio/studio-softloss-20261023-ema.safetensors", 9.362, 16, 128, 64, 8, INK_BOTH, 0, 0},
    {"studio@jeff-0846a-sub8", INK_STUDIO, "jeff-0846a-sub8/studio_000500.safetensors", 9.362, 16, 128, 64, 8, INK_BOTH, 0, 0},
    {"canonical_2um@r152-3ddec-v2-l5-epoch13", INK_CANONICAL, "canonical/r152_3ddec_v2_l5_epoch13.ckpt", 2.399, 62, 256, 128, 4, INK_FORWARD, 0, 0},
    {"hecate@2.4um", INK_HECATE, "hecate/hecate_2.4um.pth", 2.4, 64, 256, 128, 1, INK_FORWARD, 24, 0},
    {"hecate@9.6um", INK_HECATE, "hecate/hecate_9.6um.pth", 9.6, 16, 64, 32, 1, INK_FORWARD, 96, 0},
    /* not an SDK profile: scrollprize/ink_paris4_3d_4.8um_gambiarra on a surface volume rendered at 4.8 um (lib/ink_gambiarra.c) */
    {"gambiarra@paris4-4.8um", INK_GAMBIARRA, "gambiarra/model.safetensors", 4.8, 64, 64, 32, 8, INK_FORWARD, 0, 0},
    /* scrollprize/ink_3d_dino_guided (ckpt_78k_fullsup, its EMA weights) on a surface volume at 2.4 um (lib/ink_dino3d.c) */
    {"dino3d@guided-78k", INK_DINO3D, "dino3d/dino78k-ema.safetensors", 2.4, 128, 256, 128, 1, INK_FORWARD, 0, 0},
    /* DomRusso2/reader-v5, for surface volumes at 8 to 9.6 um (lib/ink_reader5.c) */
    {"reader5@v5", INK_READER5, "reader-v5/reader-v5.pt", 8.64, 21, 384, 192, 1, INK_BOTH, 0, 0},
    /* our own small net for a quick look (lib/ink_ink2d.c; docs/nets.md, "ink2d") */
    {"ink2d@small-2.8m", INK_INK2D, "ink2d-small-2.8m/ink2d-small-2.8m.safetensors", 9.362, 17, 256, 128, 8, INK_BOTH, 0, 0},
};
const int ink_nprofiles = (int)(sizeof ink_profiles / sizeof ink_profiles[0]);

const ink_profile *ink_profile_find(const char *id)
{
    for (int i = 0; i < ink_nprofiles; i++)
        if (!strcmp(ink_profiles[i].id, id)) return &ink_profiles[i];
    return nullptr;
}
static const char *FAMN[INK_NFAM] = {"timesformer", "v8in", "canonical2um", "hecate", "ink9um", "studio", "gambiarra", "dino3d", "reader5", "ink2d"};
const char *ink_family_name(ink_family f) { return f >= 0 && f < INK_NFAM ? FAMN[f] : "?"; }
static const ink_ops *OPS[INK_NFAM] = {[INK_TIMESFORMER] = &ink_timesformer_ops, [INK_V8IN] = &ink_v8in_ops, [INK_INK9UM] = &ink_ink9um_ops,
                                        [INK_STUDIO] = &ink_studio_ops, [INK_CANONICAL] = &ink_canonical_ops, [INK_HECATE] = &ink_hecate_ops,
                                        [INK_GAMBIARRA] = &ink_gambiarra_ops, [INK_DINO3D] = &ink_dino3d_ops, [INK_READER5] = &ink_reader5_ops, [INK_INK2D] = &ink_ink2d_ops};

/* ---- parameter registry: the current model's ---- */
static ink_reg G;
static ink_model *CURM;   /* whose G is */
#define REG G.e
#define NREG G.n
#define CREG G.cap
#define NPAR G.npar

/* m's parameters and formats are the ones its steps are built with: before anything that builds one (several models may be open) */
void ink_use(ink_model *m)
{
    if (CURM != m) {
        if (CURM) CURM->reg = G;
        else ink_reg_reset();
        G = m->reg, m->reg = (ink_reg){0}, CURM = m;
    }
    nt_prec_file(m->prec), nt_store16(m->s16);
}

nt ink_find(const char *name)
{
    for (int i = NREG - 1; i >= 0; i--)
        if (!strcmp(REG[i].name, name)) return REG[i].p;
    return nullptr;
}
static nt vP(int rank, const int64_t *sh, double init, int state, const char *fmt, va_list ap)
{
    char nm[256];
    vsnprintf(nm, sizeof nm, fmt, ap);
    nt p = ink_find(nm);
    if (p) {
        for (int i = 0; i < rank; i++)
            if (nt_dim(p, i) != sh[i]) { fprintf(stderr, "ink: %s: shape changed\n", nm); exit(1); }
        return p;
    }
    p = state ? nt_state(nm, rank, sh) : nt_param(nm, rank, sh);
    if (init > 0) nt_init_normal(p, init, (uint64_t)NREG + 1);
    else if (init < 0) nt_init_uniform(p, -init, -init, 0);
    if (NREG == CREG) REG = realloc(REG, sizeof *REG * (size_t)(CREG = CREG ? 2 * CREG : 512));
    REG[NREG].p = p, REG[NREG].name = strdup(nm), REG[NREG].state = state, NREG++;
    NPAR += nt_numel(p);
    return p;
}
nt ink_P(int rank, const int64_t *sh, double init, int state, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    nt p = vP(rank, sh, init, state, fmt, ap);
    va_end(ap);
    return p;
}
nt ink_P1(int64_t n, double init, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    nt p = vP(1, (int64_t[]){n}, init, 0, fmt, ap);
    va_end(ap);
    return p;
}
void ink_reg_reset(void)
{
    for (int i = 0; i < NREG; i++) free(REG[i].name);
    free(REG), REG = nullptr, NREG = CREG = 0, NPAR = 0;
}
int64_t ink_reg_count(void) { return NPAR; }
int ink_reg_params(nt *p, const char **names)
{
    int n = 0;
    for (int i = 0; i < NREG; i++)
        if (!REG[i].state) {
            if (p) p[n] = REG[i].p;
            if (names) names[n] = REG[i].name;
            n++;
        }
    return n;
}
int ink_test_nparams(void) { return NREG; }   /* the registry, for tests' own training loops */
nt ink_test_param(int i) { return REG[i].p; }

/* ---- layers ---- */
nt ink_chanv(nt v, int rank)
{
    int64_t s[NT_MAXDIM];
    for (int i = 0; i < rank; i++) s[i] = i == 1 ? nt_dim(v, 0) : 1;
    return nt_reshape(v, rank, s);
}
nt ink_conv(nt x, const char *pre, int64_t co, const int *k, const int *s, const int *p, int bias)
{
    const int nd = nt_rank(x) - 2;
    int64_t ws[5] = {co, nt_dim(x, 1)};
    int64_t fan = nt_dim(x, 1);
    for (int i = 0; i < nd; i++) ws[2 + i] = k[i], fan *= k[i];
    nt w = ink_P(2 + nd, ws, sqrt(2.0 / (double)fan), 0, "%s.weight", pre);
    nt y = nt_conv(x, w, s, p, nullptr, 1);
    return bias ? nt_add(y, ink_chanv(ink_P1(co, 0, "%s.bias", pre), nt_rank(y))) : y;
}
nt ink_linear(nt x, const char *pre, int64_t out, int bias)
{
    const int64_t in = nt_dim(x, -1);
    nt w = ink_P(2, (int64_t[]){out, in}, 1 / sqrt((double)in), 0, "%s.weight", pre);
    nt y = nt_matmul(x, nt_transpose(w, 0, 1));
    return bias ? nt_add(y, ink_P1(out, 0, "%s.bias", pre)) : y;
}
int ink_training;
nt ink_bn(nt x, const char *pre, double eps)
{
    const int64_t c = nt_dim(x, 1);
    const int r = nt_rank(x);
    nt g = ink_P1(c, -1, "%s.weight", pre), b = ink_P1(c, 0, "%s.bias", pre);
    nt m = ink_P(1, (int64_t[]){c}, 0, 1, "%s.running_mean", pre), v = ink_P(1, (int64_t[]){c}, -1, 1, "%s.running_var", pre);
    if (ink_training) {   /* torch's train mode: batch statistics (biased); the running ones moved by 0.1 (variance unbiased) */
        const unsigned ax = ((1u << r) - 1) & ~2u;
        nt bm = nt_mean(x, ax, 1), xc = nt_sub(x, bm), bv = nt_mean(nt_square(xc), ax, 1);   /* [1][C][1..] */
        const double n = (double)(nt_numel(x) / c);
        nt_assign(m, nt_add(nt_muls(m, 0.9), nt_muls(nt_reshape(nt_detach(bm), 1, (int64_t[]){c}), 0.1)));
        nt_assign(v, nt_add(nt_muls(v, 0.9), nt_muls(nt_reshape(nt_detach(bv), 1, (int64_t[]){c}), 0.1 * n / (n - 1))));
        return nt_add(nt_mul(nt_mul(xc, nt_rsqrt(nt_adds(bv, eps))), ink_chanv(g, r)), ink_chanv(b, r));
    }
    nt sc = nt_mul(g, nt_rsqrt(nt_adds(v, eps)));   /* per channel: (x - m) g / sqrt(v + eps) + b */
    return nt_add(nt_mul(x, ink_chanv(sc, r)), ink_chanv(nt_sub(b, nt_mul(m, sc)), r));
}
nt ink_ln(nt x, const char *pre, double eps)
{
    const int64_t c = nt_dim(x, -1);
    return nt_layer_norm(x, ink_P1(c, -1, "%s.weight", pre), ink_P1(c, 0, "%s.bias", pre), eps);
}
/* GroupNorm. ink_gn_once (ink_forward sets it while a net that only reads is laid out; INK_GN=0, 1: never, always): both sums in one pass over the map, where nt_group_norm's second waits for the first's mean, and the mean and deviation made for every
   voxel where the map is read, a handful of operations more in place of two launches a norm. The mean of x^2 less the mean's square cancels where |mean| >> deviation: a conv's answers have means of their deviations' size or less */
_Thread_local int ink_gn_once;
nt ink_gn(nt x, const char *pre, int groups, double eps)
{
    const char *e = getenv("INK_GN");
    const int64_t C = nt_dim(x, 1);
    if (!(e && *e ? atoi(e) : ink_gn_once)) return nt_group_norm(x, groups, ink_P1(C, -1, "%s.weight", pre), ink_P1(C, 0, "%s.bias", pre), eps);
    const int r = nt_rank(x);
    const int64_t N = nt_dim(x, 0), G = groups, m = nt_numel(x) / (N * C), n = m * (C / G), g4[4] = {N, G, 1, 1}, c4[4] = {N, G, C / G, m};
    int64_t s[NT_MAXDIM], c[NT_MAXDIM];
    for (int i = 0; i < r; i++) s[i] = nt_dim(x, i), c[i] = i == 1 ? C : 1;
    nt v = nt_reshape(x, 3, (int64_t[]){N, G, n}), u = nt_sum(v, 4, 1), q = nt_sum(nt_square(v), 4, 1);
    u = nt_muls(nt_reshape(nt_expand(nt_reshape(u, 4, g4), 4, c4), r, s), 1. / (double)n), q = nt_muls(nt_reshape(nt_expand(nt_reshape(q, 4, g4), 4, c4), r, s), 1. / (double)n);
    nt y = nt_mul(nt_sub(x, u), nt_rsqrt(nt_adds(nt_max(nt_sub(q, nt_square(u)), nt_const(0)), eps)));
    return nt_add(nt_mul(y, nt_reshape(ink_P1(C, -1, "%s.weight", pre), r, c)), nt_reshape(ink_P1(C, 0, "%s.bias", pre), r, c));
}
nt ink_sl(nt x, int axis, int64_t lo, int64_t hi)
{
    int64_t a[NT_MAXDIM] = {0}, b[NT_MAXDIM];
    const int r = nt_rank(x);
    if (axis < 0) axis += r;
    for (int i = 0; i < r; i++) b[i] = nt_dim(x, i);
    a[axis] = lo, b[axis] = hi;
    return nt_slice(x, a, b);
}
nt ink_cat2(nt a, nt b, int axis) { return nt_concat(2, (nt[]){a, b}, axis < 0 ? axis + nt_rank(a) : axis); }
nt ink_rs(nt x, int rank, ...)
{
    int64_t s[NT_MAXDIM];
    va_list ap;
    va_start(ap, rank);
    for (int i = 0; i < rank; i++) s[i] = va_arg(ap, int64_t);
    va_end(ap);
    return nt_reshape(x, rank, s);
}

/* ---- synthetic weights (the tests'; scripts/inksdk_fixture.py sets the PyTorch model the same way) ---- */
double ink_synth(const char *name, int64_t i)
{
    uint32_t h = 2166136261u;
    for (const char *c = name; *c; c++) h = (h ^ (uint8_t)*c) * 16777619u;
    uint32_t x = h + (uint32_t)((uint64_t)i * 2654435761u);
    x ^= x >> 16, x *= 0x45d9f3bu, x ^= x >> 16, x *= 0x45d9f3bu, x ^= x >> 16;
    return x / 4294967296.0;
}
static int ends(const char *s, const char *t)
{
    const size_t a = strlen(s), b = strlen(t);
    return a >= b && !strcmp(s + a - b, t);
}
void ink_model_synth(ink_model *m)
{
    ink_use(m);
    for (int k = 0; k < NREG; k++) {
        const char *nm = REG[k].name;
        if (ends(nm, ".inv_freqs") || ends(nm, ".scales")) continue;   /* architecture constants */
        nt p = REG[k].p;
        const int64_t n = nt_numel(p), r = nt_rank(p), fan = r >= 2 ? n / nt_dim(p, 0) : 1;
        float *v = malloc(sizeof(float) * (size_t)n);
        for (int64_t i = 0; i < n; i++) {
            const double u = ink_synth(nm, i), s = 2 * u - 1;
            v[i] = (float)(ends(nm, ".running_var") ? 0.5 + u : ends(nm, ".running_mean") ? 0.2 * s
                           : r >= 2 ? s * sqrt(3.0 / (double)fan) : r == 1 && ends(nm, ".weight") ? 1 + 0.2 * s
                           : ends(nm, ".bias") ? 0.1 * s : 0.5 * s);
        }
        nt_param_set(p, v);
        free(v);
    }
    if (OPS[m->p->fam]->loaded) OPS[m->p->fam]->loaded(m);
}

/* ---- models ---- */
static int is_safetensors(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    unsigned char h[9] = {0};
    const size_t n = fread(h, 1, 9, f);
    fclose(f);
    return n == 9 && h[8] == '{';
}
ink_model *ink_model_open(const ink_profile *p, const char *ckpt, int batch)
{
    if (!p || p->fam < 0 || p->fam >= INK_NFAM || !OPS[p->fam]) {
        fprintf(stderr, "ink: no port of the %s family\n", p ? ink_family_name(p->fam) : "?");
        return nullptr;
    }
    const ink_ops *o = OPS[p->fam];
    ink_model *m = calloc(1, sizeof *m);
    m->p = p, m->batch = batch > 0 ? batch : p->batch;
    ink_formats(m, nullptr);
    if (o->open && o->open(m, ckpt) < 0) return free(m), nullptr;
    ink_use(m);
    /* the parameters: one build of the net (nothing runs: no outputs) */
    nt_step_begin();
    o->forward(m, nt_full(NT_F32, 5, (int64_t[]){m->batch, 1, p->depth, p->tile, p->tile}, 0));
    nt_step_end();
    m->nparams = ink_reg_count();
    if (ckpt) {
        const int st = is_safetensors(ckpt);
        if (st < 0) { fprintf(stderr, "ink: cannot open %s\n", ckpt); ink_model_free(m); return nullptr; }
        int n;
        if (st) n = nt_load_safetensors(ckpt) == 0 ? 1 : -1;
        else {
            if (m->ptkey) n = nt_load_pt(ckpt, m->ptkey, nullptr);
            else if ((n = nt_load_pt(ckpt, nullptr, nullptr)) <= 0) n = nt_load_pt(ckpt, "state_dict", nullptr);
        }
        if (n <= 0) { fprintf(stderr, "ink: %s: no tensors loaded\n", ckpt); ink_model_free(m); return nullptr; }
    }
    if (o->loaded) o->loaded(m);
    nt_prec_file(nullptr), nt_store16(0);
    return m;
}
static void dice_trainer_free(ink_model *m);
void ink_model_free(ink_model *m)
{
    if (!m) return;
    ink_use(m);
    dice_trainer_free(m);
    nt_free_all();
    ink_reg_reset(), CURM = nullptr;
    free(m->cfg), free(m->tab), free(m);
}
int64_t ink_model_nparams(const ink_model *m) { return m->nparams; }
int ink_model_batch(const ink_model *m) { return m->batch; }
nt ink_forward(ink_model *m, nt x) { ink_use(m), ink_gn_once = 1; nt y = OPS[m->p->fam]->forward(m, x); return ink_gn_once = 0, y; }
void ink_model_prec(ink_model *m, const char *set) { m->prec = set; }
/* reader5's formats: "16bit" all in 16 bits; "mixed" (its default) with the layers in 8 bits whose rounding does not show, its maps
   as near f32's as the 16-bit ones; "fast" with every layer in 8 bits that is faster so, but the stems, the first depth pools and the
   autofocus nets (their offset moves the slab read: the largest loss of all). docs/nets.md, "reader-v5", has the measurements.
   (site names: NWC_PREC_SITES; '?': the --dir auto graph, the autofocus nets alone, has none of them) */
#define R5_SAFE "?~stages.2 8.8..; ?~stages.4 8.8..; ?~stages.5 8.8..; ?~volumetric.enc5 8.8.."
static const char *const r5_set[3][2] = {
    {"16bit", ""},
    {"mixed", "=" R5_SAFE},
    {"fast", "=" R5_SAFE "; ?~stages. 8.8..; ?~shared_decoder 8.8..; ?~volumetric.enc2 8.8..; ?~volumetric.enc3 8.8..; ?~volumetric.down 8.8..; ?~volumetric.dec 8.8.."},
};
/* studio@softloss-20261023's: 8 bits but in the stem, the first residual block and the head (docs/nets.md, "Studio: mixed or
   16-bit"), by the sites' names, so for any window. The convs' own outputs, which only their group norm and the residual sum read,
   stay in 16 bits: rounding them to 8 cost a kernel each and .0005 of the maps' likeness to 16 bits. With the group norms of ink_gn_once
   a conv's own output is no site, and stays so by itself: the last line is for INK_GN=0 */
static const char STUDIO_MIXED[] = "=~:enc.0.1. 8.8..; ~:enc.1. 8.8..; ~:enc.2. 8.8..; ~:enc.3. 8.8..; ~:enc.4. 8.8..; ~:down. 8.8..; ~:up. 8.8..; ~:fuse. 8.8..; ~:dec. 8.8..; ?~act:conv: f....";
const char *ink_formats(ink_model *m, const char *prec)
{
    if (m->p->fam == INK_STUDIO && prec) {
        /* (without block-scaled mma, the 30 and 40 series, 8 bits only cost time: RTX 4070 Ti Super 6.45 s mixed, 5.26 in 16 bits) */
        if (!strcmp(prec, "auto")) prec = nwc_gpu_has(GPU_MXMMA) && !strcmp(m->p->id, "studio@softloss-20261023") ? "mixed" : "16bit";
        m->s16 = NT_S16_MX, m->prec = getenv("NWC_PREC_SET") ? nullptr : !strcmp(prec, "mixed") ? STUDIO_MIXED : "";
        return !strcmp(prec, "mixed") ? "mixed" : "16bit";
    }
    if (m->p->fam == INK_INK9UM) {   /* (docs/nets.md, "ink_9um: maps in 16 bits": judged on Reader V3 and V4, the default of V3 alone) */
        const int s = prec ? !strcmp(prec, "16bit") : !strcmp(m->p->id, "ink_9um@reader-v3");
        m->s16 = s ? NT_S16 : 0;
        return s ? "16bit" : "32bit";
    }
    if (m->p->fam == INK_INK2D) {   /* (docs/nets.md, "ink2d") */
        const int s = !prec || !strcmp(prec, "16bit");
        m->s16 = s ? NT_S16 : 0;
        return s ? "16bit" : "32bit";
    }
    if (m->p->fam != INK_READER5) return nullptr;
    for (int i = 0; i < 3; i++)
        if (!strcmp(r5_set[i][0], prec ? prec : "mixed")) {
            m->s16 = NT_S16, m->prec = !prec && getenv("NWC_PREC_SET") ? nullptr : r5_set[i][1];
            return r5_set[i][0];
        }
    return nullptr;
}

/* ---- running ---- */
static ink_stats ST;
double ink_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
void ink_stats_reset(void) { memset(&ST, 0, sizeof ST); }
void ink_stats_add(double step_s, int64_t tiles) { ST.step_s += step_s, ST.tiles += tiles, ST.steps++; }
ink_stats ink_last_stats(void) { return ST; }
static int FLOATMAPS;
void ink_set_float_maps(int on) { FLOATMAPS = on; }
int ink_float_maps(void) { return FLOATMAPS; }

void ink_run_tiles(ink_model *m, const float *x, int64_t n, float *y)
{
    const ink_profile *p = m->p;
    const int64_t B = m->batch, tv = (int64_t)p->depth * p->tile * p->tile, to = (int64_t)p->tile * p->tile * (m->outs > 1 ? m->outs : 1);
    float *xb = nullptr, *yb = nullptr;
    for (int64_t i = 0; i < n; i += B) {
        const int64_t k = n - i < B ? n - i : B;
        const float *xi = x + i * tv;
        float *yi = y + i * to;
        if (k < B) {   /* the last batch, padded: one program for every step */
            xb = xb ? xb : calloc((size_t)(B * tv), sizeof(float)), yb = yb ? yb : malloc(sizeof(float) * (size_t)(B * to));
            memcpy(xb, xi, sizeof(float) * (size_t)(k * tv)), memset(xb + k * tv, 0, sizeof(float) * (size_t)((B - k) * tv));
            xi = xb, yi = yb;
        }
        const double t0 = ink_now();
        nt_step_begin();
        nt_out(ink_forward(m, nt_input(NT_F32, 5, (int64_t[]){B, 1, p->depth, p->tile, p->tile}, xi)), yi);
        nt_step_end();
        ink_stats_add(ink_now() - t0, k);
        if (k < B) memcpy(y + i * to, yb, sizeof(float) * (size_t)(k * to));
    }
    free(xb), free(yb);
    nt_prec_file(nullptr), nt_store16(0);   /* (the caller's own steps: the environment's) */
}

/* ink_run_piped: a ring of batches, each free -> prepared -> run -> free */
enum { PIPE_SLOTS = 5, PIPE_PREP = 3 };
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int st[PIPE_SLOTS];     /* 0 free, 1 prepared, 2 run */
    int64_t of[PIPE_SLOTS]; /* the batch the slot serves next */
    float *x[PIPE_SLOTS], *y[PIPE_SLOTS];
    int64_t n, nb, B, tv, to, next;
    void (*prep)(void *, int64_t, float *);
    void (*blend)(void *, int64_t, const float *);
    void *arg;
} pipe_run;
static int64_t pipe_len(const pipe_run *r, int64_t b) { return r->n - b * r->B < r->B ? r->n - b * r->B : r->B; }
static void pipe_wait(pipe_run *r, int64_t b, int st)   /* until batch b's slot serves it and is in state st */
{
    const int s = (int)(b % PIPE_SLOTS);
    pthread_mutex_lock(&r->mu);
    while (r->of[s] != b || r->st[s] != st) pthread_cond_wait(&r->cv, &r->mu);
    pthread_mutex_unlock(&r->mu);
}
static void pipe_set(pipe_run *r, int64_t b, int st)
{
    const int s = (int)(b % PIPE_SLOTS);
    pthread_mutex_lock(&r->mu);
    r->st[s] = st;
    if (!st) r->of[s] = b + PIPE_SLOTS;
    pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->mu);
}
static void *pipe_prep(void *v)
{
    pipe_run *r = v;
    for (;;) {
        pthread_mutex_lock(&r->mu);
        const int64_t b = r->next++;
        pthread_mutex_unlock(&r->mu);
        if (b >= r->nb) return nullptr;
        pipe_wait(r, b, 0);
        float *x = r->x[b % PIPE_SLOTS];
        const int64_t k = pipe_len(r, b);
        for (int64_t i = 0; i < k; i++) r->prep(r->arg, b * r->B + i, x + i * r->tv);
        if (k < r->B) memset(x + k * r->tv, 0, sizeof(float) * (size_t)((r->B - k) * r->tv));   /* one program for every step */
        pipe_set(r, b, 1);
    }
}
static void *pipe_blend(void *v)
{
    pipe_run *r = v;
    for (int64_t b = 0; b < r->nb; b++) {
        pipe_wait(r, b, 2);
        for (int64_t i = 0; i < pipe_len(r, b); i++) r->blend(r->arg, b * r->B + i, r->y[b % PIPE_SLOTS] + i * r->to);
        pipe_set(r, b, 0);
    }
    return nullptr;
}
static float *sum_num, *sum_den;
void ink_set_sums(float *num, float *den) { sum_num = num, sum_den = den; }
int ink_has_sums(const ink_profile *p) { return p->fam == INK_CANONICAL || p->fam == INK_HECATE || p->fam == INK_INK9UM || p->fam == INK_DINO3D || p->fam == INK_READER5 ? 1 : p->fam == INK_INK2D ? 2 : 0; }
void ink_add_sums(const float *num, const float *den, int64_t n)
{
    if (!sum_num) return;
    for (int64_t i = 0; i < n; i++) sum_num[i] += num[i], sum_den[i] += den[i];
}
void ink_run_piped(ink_model *m, int64_t n, void (*prep)(void *, int64_t, float *), void (*blend)(void *, int64_t, const float *), void *arg)
{
    if (n <= 0) return;
    const ink_profile *p = m->p;
    const char *es = getenv("INK_SYNC");
    const int sync = es && *es && strcmp(es, "0");
    const int64_t B = m->batch;
    pipe_run r = {.n = n, .nb = (n + B - 1) / B, .B = B, .tv = (int64_t)p->depth * p->tile * p->tile, .to = (int64_t)p->tile * p->tile * (m->outs > 1 ? m->outs : 1),
                  .prep = prep, .blend = blend, .arg = arg};
    pthread_mutex_init(&r.mu, nullptr), pthread_cond_init(&r.cv, nullptr);
    for (int s = 0; s < PIPE_SLOTS; s++) {
        r.of[s] = s;
        r.x[s] = nt_host_alloc(sizeof(float) * (size_t)(B * r.tv)), r.y[s] = nt_host_alloc(sizeof(float) * (size_t)(B * r.to));
        if (!r.x[s] || !r.y[s]) { fprintf(stderr, "ink: no host memory for the tiles\n"); exit(1); }
    }
    pthread_t pt[PIPE_PREP], bt;
    int bad = pthread_create(&bt, nullptr, pipe_blend, &r);
    for (int i = 0; i < PIPE_PREP; i++) bad |= pthread_create(&pt[i], nullptr, pipe_prep, &r);
    if (bad) { fprintf(stderr, "ink: no thread\n"); exit(1); }
    int64_t flying = -1;   /* the batch launched and not delivered: the next launch, or nt_sync, delivers it */
    double wait = 0;
    const double t0 = ink_now();
    for (int64_t b = 0; b < r.nb; b++) {
        const double tw = ink_now();
        pipe_wait(&r, b, 1);
        wait += ink_now() - tw;
        nt_step_begin();
        nt_out(ink_forward(m, nt_input_ref(NT_F32, 5, (int64_t[]){B, 1, p->depth, p->tile, p->tile}, r.x[b % PIPE_SLOTS])), r.y[b % PIPE_SLOTS]);
        const int as = !sync && b > 0;   /* (the first: compiled on its own) */
        if (as) nt_step_end_async();
        else nt_step_end();
        if (flying >= 0) pipe_set(&r, flying, 2);
        flying = b;
        if (!as) pipe_set(&r, b, 2), flying = -1;
        ST.tiles += pipe_len(&r, b), ST.steps++;
    }
    if (flying >= 0) nt_sync(), pipe_set(&r, flying, 2);
    ST.step_s += ink_now() - t0 - wait;
    for (int i = 0; i < PIPE_PREP; i++) pthread_join(pt[i], nullptr);
    pthread_join(bt, nullptr);
    for (int s = 0; s < PIPE_SLOTS; s++) nt_host_free(r.x[s]), nt_host_free(r.y[s]);
    pthread_mutex_destroy(&r.mu), pthread_cond_destroy(&r.cv);
    nt_prec_file(nullptr), nt_store16(0);   /* (the caller's own steps: the environment's) */
}

int ink_grid(int64_t len, int tile, int stride, int64_t *pos)
{
    int n = 0;
    if (len < tile) return 0;
    for (int64_t s = 0; s <= len - tile; s += stride) pos[n++] = s;
    if (pos[n - 1] != len - tile) pos[n++] = len - tile;
    return n;
}

int64_t ink_infer(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, float *fwd, float *rev, uint8_t *valid)
{
    ink_stats_reset();
    ink_use(m);
    const double t0 = ink_now();
    const int64_t r = OPS[m->p->fam]->infer(m, vol, D, H, W, dir, fwd, rev, valid);
    nt_prec_file(nullptr), nt_store16(0);
    ST.host_s = ink_now() - t0 - ST.step_s;
    return r;
}

/* a training tile of the timesformer / v8in pipelines: planes z0.. z0 + nd - 1 (reversed for INK_REVERSE), u8 clipped to 200,
   times scale; 0 when no plane has CT in the tile (the pipelines run no such tile) */
int ink_prepare_clip(const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, int64_t y0, int64_t x0, int64_t z0, int nd,
                     int T, float scale, float *out)
{
    if (z0 < 0 || z0 + nd > D) return -1;
    int any = 0;
    for (int z = 0; z < nd; z++) {
        const int64_t zz = dir == INK_REVERSE ? z0 + nd - 1 - z : z0 + z;
        for (int y = 0; y < T; y++)
            for (int x = 0; x < T; x++) {
                const int64_t yy = y0 + y, xx = x0 + x;
                const int u = yy < H && xx < W ? vol[(zz * H + yy) * W + xx] : 0;
                any |= u > 0;
                out[((int64_t)z * T + y) * T + x] = (float)(u < 200 ? u : 200) * scale;
            }
    }
    return any;
}

/* ---- the timesformer / v8in training recipe ---- */
typedef struct {
    nt_opt opt;
    nt *ps;
    int n;
    int64_t step;
} dice_trainer;
int64_t ink_train_steps(const ink_model *m) { return m->train ? ((const dice_trainer *)m->train)->step : 0; }
static void dice_trainer_free(ink_model *m)
{
    dice_trainer *t = m->train;
    if (!t) return;
    nt_opt_free(&t->opt), free(t->ps), free(t), m->train = nullptr;
}
/* smp DiceLoss(mode binary, from logits): over the whole batch, 0 without positives; + SoftBCEWithLogitsLoss(smooth 0.25) */
static nt dice_softbce(nt lg, nt y)
{
    nt p = nt_sigmoid(lg);
    nt inter = nt_sum_all(nt_mul(p, y)), card = nt_add(nt_sum_all(p), nt_sum_all(y));
    nt dice = nt_sub(nt_const(1), nt_div(nt_muls(inter, 2), nt_max(card, nt_const(1e-7))));
    dice = nt_mul(dice, nt_cast(nt_gt(nt_sum_all(y), nt_const(0)), NT_F32));
    nt st = nt_adds(nt_muls(y, 0.5), 0.25);   /* (1 - y) 0.25 + y 0.75 */
    nt bce = nt_mean_all(nt_add(nt_sub(nt_relu(lg), nt_mul(lg, st)), nt_log(nt_adds(nt_exp(nt_neg(nt_abs(lg))), 1))));
    return nt_add(nt_muls(dice, 0.5), nt_muls(bce, 0.5));
}
static nt dice_bce_loss(ink_model *m, nt x, nt y, nt mask, void *arg)
{
    nt (*logits)(ink_model *, nt) = (nt (*)(ink_model *, nt))arg;
    (void)mask;
    ink_training = 1;
    nt lg = logits(m, x);
    ink_training = 0;
    const int64_t B = nt_dim(y, 0), T = nt_dim(y, 3), h = nt_dim(lg, 2), w = nt_dim(lg, 3);
    if (h != T || w != T)   /* F.interpolate(nearest) to h x w: pixel (i T / h, j T / w) */
        y = nt_reshape(nt_slice(nt_reshape(y, 6, (int64_t[]){B, 1, h, T / h, w, T / w}), (int64_t[]){0, 0, 0, 0, 0, 0},
                                (int64_t[]){B, 1, h, 1, w, 1}), 4, (int64_t[]){B, 1, h, w});
    return dice_softbce(lg, y);
}
double ink_train_dice_bce(ink_model *m, nt (*logits)(ink_model *, nt), double lr0, double wd, const float *x, const float *y,
                          const float *mask, double lr)
{
    if (mask) { fprintf(stderr, "ink: %s: the recipe has no loss mask\n", m->p->id); return NAN; }
    return ink_train_adamw(m, lr0, wd, dice_bce_loss, (void *)logits, x, y, mask, lr);
}
double ink_train_adamw(ink_model *m, double lr0, double wd, nt (*loss)(ink_model *, nt x, nt y, nt mask, void *), void *arg,
                       const float *x, const float *labels, const float *mask, double lr)
{
    dice_trainer *t = m->train;
    if (!t) {
        t = m->train = calloc(1, sizeof *t);
        t->n = ink_reg_params(nullptr, nullptr);
        t->ps = malloc(sizeof(nt) * (size_t)t->n);
        ink_reg_params(t->ps, nullptr);
        nt_opt_init(&t->opt, NT_ADAMW, t->n, t->ps);
        t->opt.beta1 = 0.9, t->opt.beta2 = 0.999, t->opt.eps = 1e-8, t->opt.wd = wd;   /* torch.optim.AdamW's defaults */
    }
    t->opt.lr = lr > 0 ? lr : -lr * lr0;
    t->step++;
    const ink_profile *p = m->p;
    const int64_t B = m->batch, T = p->tile;
    float loss_v = 0;
    nt_step_begin();
    nt xi = nt_input(NT_F32, 5, (int64_t[]){B, 1, p->depth, T, T}, x), yi = nt_input(NT_F32, 4, (int64_t[]){B, 1, T, T}, labels);
    nt l = loss(m, xi, yi, mask ? nt_input(NT_F32, 4, (int64_t[]){B, 1, T, T}, mask) : nullptr, arg);
    nt *g = malloc(sizeof(nt) * (size_t)t->n);
    nt_grad(l, t->n, t->ps, g);
    /* clip_grad_norm_(1.0): g max_norm / (|g| + 1e-6) when that is under 1; the squared norms gathered 32 at a time (one
       kernel may touch at most 256 buffers) */
    nt ss = nt_const(0);
    for (int i0 = 0; i0 < t->n; i0 += 32) {
        nt e[32];
        const int k = t->n - i0 < 32 ? t->n - i0 : 32;
        for (int i = 0; i < k; i++) e[i] = ink_rs(nt_sum_all(nt_square(g[i0 + i])), 1, (int64_t)1);
        ss = nt_add(ss, nt_sum_all(nt_concat(k, e, 0)));
    }
    nt sc = nt_min(nt_div(nt_const(1.0), nt_adds(nt_sqrt(ss), 1e-6)), nt_const(1));
    for (int i = 0; i < t->n; i++) g[i] = nt_mul(g[i], sc);
    nt_opt_step(&t->opt, g);
    nt_out(l, &loss_v);
    nt_step_end();
    free(g);
    return loss_v;
}

double ink_train_step(ink_model *m, const float *x, const float *y, const float *mask, double lr)
{
    const ink_ops *o = OPS[m->p->fam];
    if (!o->train) { fprintf(stderr, "ink: no training recipe for the %s family\n", ink_family_name(m->p->fam)); return NAN; }
    ink_use(m);
    const double l = o->train(m, x, y, mask, lr);
    nt_prec_file(nullptr), nt_store16(0);
    return l;
}
int ink_prepare_tile(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, int64_t y0, int64_t x0, float *out)
{
    const ink_ops *o = OPS[m->p->fam];
    return o->prepare ? o->prepare(m, vol, D, H, W, dir, y0, x0, out) : -1;
}
