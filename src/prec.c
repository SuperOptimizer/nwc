/* NWC_PREC=search: the compiler picks each site's precision (nwc.h: an activation or gradient NWC_ACT would store, a
   direct conv's weight operand) among f32, bf16, fp8 and mx4, once per graph key and device:
   1. calibration: the all-f32 program runs once on the step's own batch with a sample of every site's tensor as an extra
      output (whole channel blocks: batch 0, a slab of depth slices); each site's relative RMS error in each format
      (the reference's codecs) prunes the formats over NWC_PREC_BUDGET (default 0.2);
   2. candidates: each site at the cheapest format the prune allows, capped at bf16, fp8, or not (mx4), and acts as pruned
      with gradients capped at fp8; each is built (schedule 0, cached tiles) and timed against the all-f32 program;
   3. training A/B (NWC_PREC_PICK=bits, the default: the candidates cheapest first, mx4, until one passes; time: every
      candidate 3% faster than the best so far): from the same parameters, the f32 program and the candidate take NWC_PREC_STEPS (8) steps on
      the batch; a candidate passes when every output (the loss), averaged over the last half of the steps, is within
      NWC_PREC_TOL (0.01) relative of f32's (a training that does not reproduce itself, from the device's atomics in a
      chaotic net, compares the first half, quarter, ... of the steps, the most whose two f32 runs agree within tol / 2;
      the bound is then also at least twice their deviation; a deviation in the upper half of the bound is measured
      NWC_PREC_REPEAT (2) more times and the largest counts). bits keeps the first passing; time the fastest passing one (none: f32; a candidate must beat the best so
      far by 3%, so ties keep the earlier, more precise one); the parameters restored, the choice cached in
      <cache>/prec. NWC_PREC_VERBOSE=1 reports; NWC_PREC_FORCE=<pattern> sets the sites cyclically (tests, any backend).
   A choice is a string, one character a site in site order: f f32, b bf16, 8 fp8, 4 mx4 (a weight operand: 4 e2m1 on the
   kind::mxf4 mma when its input is mx4 (e4m3 when fp8), 8 e4m3 on the block-scaled mma when its input is MX (an mx4 one
   widened), else bf16; b bf16 mma; f f32 FMA). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <time.h>
#include "prec.h"

static const char *const skn[5] = {"act", "grad", "sact", "sgrad", "weight"};
typedef psite site;

static int lvl(char c) { return c == 'b' ? 1 : c == '8' ? 2 : c == '4' ? 3 : 0; }
static const char lvc[4] = {'f', 'b', '8', '4'};
static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
double nwc_prec_now(void) { return now(); }
static uint64_t fnv(const char *s)
{
    uint64_t h = 1469598103934665603ull;
    while (*s) h = (h ^ (uint8_t)*s++) * 1099511628211ull;
    return h;
}
static double envf(const char *n, double d)
{
    const char *e = getenv(n);
    return e && *e ? atof(e) : d;
}
static int verbose(void)
{
    const char *e = getenv("NWC_PREC_VERBOSE");
    return e && *e && strcmp(e, "0");
}

/* nodes reachable from the roots: an open-addressed pointer set */
typedef struct { const nt_node **k; size_t cap, n; } pset;
static int pset_add(pset *s, const nt_node *t)
{
    if (2 * (s->n + 1) > s->cap) {
        pset o = *s;
        s->cap = s->cap ? 2 * s->cap : 1024, s->n = 0, s->k = calloc(s->cap, sizeof *s->k);
        for (size_t i = 0; i < o.cap; i++)
            if (o.k[i]) pset_add(s, o.k[i]);
        free(o.k);
    }
    size_t i = ((uintptr_t)t >> 4) * 0x9e3779b97f4a7c15ull & (s->cap - 1);
    while (s->k[i]) {
        if (s->k[i] == t) return 0;
        i = (i + 1) & (s->cap - 1);
    }
    s->k[i] = t, s->n++;
    return 1;
}
static pset reach(int nr, nt_node *const *roots)
{
    pset s = {0};
    size_t n = 0, cap = 256 + (size_t)nr;
    const nt_node **st = malloc(cap * sizeof *st);
    for (int r = 0; r < nr; r++)
        if (pset_add(&s, roots[r])) st[n++] = roots[r];
    while (n) {
        const nt_node *t = st[--n];
        for (int k = 0; k < t->nin; k++)
            if (pset_add(&s, t->in[k])) {
                if (n == cap) st = realloc(st, (cap *= 2) * sizeof *st);
                st[n++] = t->in[k];
            }
    }
    free(st);
    return s;
}
static int pset_has(const pset *s, const nt_node *t)
{
    if (!s->cap) return 0;
    size_t i = ((uintptr_t)t >> 4) * 0x9e3779b97f4a7c15ull & (s->cap - 1);
    while (s->k[i]) {
        if (s->k[i] == t) return 1;
        i = (i + 1) & (s->cap - 1);
    }
    return 0;
}

/* the step's sites, by id (a[4]) */
int nwc_psites(int nr, nt_node *const *roots, site **out)
{
    size_t n;
    nt_node *const *v = nwc_step_nodes(&n);
    int ns = 0;
    for (size_t i = 0; i < n; i++)
        if ((v[i]->op == OP_QUANT || v[i]->op == OP_CONV || v[i]->op == OP_ATTN || v[i]->op == OP_MATMUL) && v[i]->a[4] > ns) ns = (int)v[i]->a[4];
    site *s = calloc((size_t)ns + 1, sizeof *s);
    pset R = roots ? reach(nr, roots) : (pset){0};
    for (size_t i = 0; i < n; i++) {
        nt_node *t = v[i];
        if (roots && !pset_has(&R, t)) continue;
        if (t->op == OP_QUANT && t->a[4] > 0) s[t->a[4] - 1] = (site){.kind = t->a[3] == 2 ? S_SACT + (int)t->a[5] : (int)t->a[5], .t = t, .p = 'f'};
        else if ((t->op == OP_CONV || t->op == OP_ATTN || t->op == OP_MATMUL) && t->a[4] > 0)
            s[t->a[4] - 1] = (site){.kind = S_W, .t = t, .p = '8'};   /* (attention: its k calibrated; a GEMM its B) */
    }
    free(R.k);
    for (int i = 0; i < ns; i++)
        if (!s[i].t) s[i].p = 'f';
    *out = s;
    return ns;
}
static int sites_of(site **out) { return nwc_psites(0, nullptr, out); }
/* the training's precision: the format most of its stored activation sites took (NWC_PREC), else NWC_ACT's; saved with a
   checkpoint (ckpt.c, nwc.prec.train) */
static char trained[8];
const char *nwc_prec_train_fmt(void)
{
    const char *a = getenv("NWC_ACT");
    if (a && *a && !nwc_prec_on() && (!strcmp(a, "bf16") || !strcmp(a, "fp8") || !strcmp(a, "mx4"))) return a;
    return *trained ? trained : nullptr;
}
static void note_trained(int nr, const int *kinds, const site *S, int ns, const char *as)
{
    int tr = 0, c[4] = {0};
    for (int r = 0; r < nr; r++) tr |= kinds[r] == 1;
    if (!tr) return;
    for (int i = 0; i < ns; i++)
        if (S[i].t && S[i].kind == S_ACT) c[lvl(as[i])]++;
    int m = 0;
    for (int l = 1; l < 4; l++) m = c[l] > c[m] ? l : m;
    static const char *const nm[4] = {"f32", "bf16", "fp8", "mx4"};
    snprintf(trained, sizeof trained, "%s", nm[m]);
}
/* an inference search's reference: inference at the precision the loaded weights were trained in (ckpt.c nwc_ckpt_trained;
   f32 for an untagged checkpoint): an mx4-trained net is judged against itself at mx4, not against f32 */
static void trained_ref(char *ref, const site *S, int ns)
{
    const char *t = nwc_ckpt_trained();
    const char c = !strcmp(t, "bf16") ? 'b' : !strcmp(t, "fp8") ? '8' : !strcmp(t, "mx4") ? '4' : 0;
    for (int i = 0; c && i < ns; i++)
        if (S[i].t) ref[i] = c == 'b' && S[i].kind != S_W && S[i].kind != S_ACT && S[i].kind != S_GRAD ? 'f' : c;
}
char *nwc_prec_ref(const site *S, int ns)
{
    char *ref = malloc((size_t)ns + 1);
    for (int i = 0; i < ns; i++) ref[i] = S[i].kind == S_W ? '8' : 'f';
    ref[ns] = 0;
    return ref;
}

/* the heads: the convs an output (kind 0: an inference output, the loss) reaches through no other conv, matmul or attention,
   their input and weight sites (head[i] 1). A head's error reaches the output undamped (a unit normal's 3 channels, a validity
   logit), and the heads are small: they stay f32 (NWC_PREC_PROTECT=0: searched like the rest). Norms and the attention
   (softmax) are no sites: f32 statistics, bf16 or f32 attention under NWC_PREC. */
static int mark_heads(int nr, nt_node *const *roots, const int *kinds, const site *S, int ns, char *head)
{
    memset(head, 0, (size_t)ns);
    const char *e = getenv("NWC_PREC_PROTECT");
    if (e && !strcmp(e, "0")) return 0;
    size_t n;
    nt_node *const *v = nwc_step_nodes(&n);
    if (!n) return 0;
    uint64_t lo = UINT64_MAX, top = 0;   /* (ids: creation order; seen indexed from the step's first) */
    for (size_t i = 0; i < n; i++) top = v[i]->id > top ? v[i]->id : top, lo = v[i]->id < lo ? v[i]->id : lo;
    char *seen = calloc((size_t)(top - lo) + 2, 1);
#define FRESH(u) ((u)->id >= lo && (u)->id <= top && !seen[(u)->id - lo])
    nt_node **st = malloc((n + (size_t)nr + 1) * sizeof *st);
    size_t sp = 0;
    int nh = 0;
    for (int r = 0; r < nr; r++)
        if (kinds[r] == 0 && FRESH(roots[r])) seen[roots[r]->id - lo] = 1, st[sp++] = roots[r];
    while (sp) {
        nt_node *t = st[--sp];
        if (t->op >= OP_MATMUL) {
            if (t->op == OP_CONV) {
                for (int i = 0; i < ns; i++)
                    if (!head[i] && (S[i].t == t || (S[i].kind != S_W && S[i].t == t->in[0]))) head[i] = 1, nh++;
            }
            continue;
        }
        for (int k = 0; k < t->nin; k++) {
            nt_node *u = t->in[k];
            if (u->op != OP_PARAM && u->op != OP_INPUT && FRESH(u)) seen[u->id - lo] = 1, st[sp++] = u;
        }
    }
#undef FRESH
    free(seen), free(st);
    return nh;
}

/* writes into the graph, undone in reverse */
typedef struct { int64_t *p, v; nt_node **q, *w; } uent;
typedef struct { uent *e; int n, cap; } ulog;
static void upush(ulog *u, uent e)
{
    if (!u) return;
    if (u->n == u->cap) u->e = realloc(u->e, (size_t)(u->cap = u->cap ? 2 * u->cap : 256) * sizeof *u->e);
    u->e[u->n++] = e;
}
static void seti(ulog *u, int64_t *p, int64_t v)
{
    if (*p == v) return;
    upush(u, (uent){p, *p, nullptr, nullptr});
    *p = v;
}
static void setp(ulog *u, nt_node **q, nt_node *w)
{
    upush(u, (uent){nullptr, 0, q, *q});
    *q = w;
}
static void undo(ulog *u)
{
    for (int i = u->n - 1; i >= 0; i--)
        if (u->e[i].p) *u->e[i].p = u->e[i].v;
        else *u->e[i].q = u->e[i].w;
    free(u->e), *u = (ulog){0};
}
void *nwc_prec_log(void) { return calloc(1, sizeof(ulog)); }

/* a site dropped (f32; a staged one at bf16, which the conv's bf16 staging does anyway): readers read its input */
static int dropped(const nt_node *t, const char *as)
{
    if (t->op != OP_QUANT || t->a[4] <= 0) return 0;
    const char c = as[t->a[4] - 1];
    return c == 'f' || (c == 'b' && t->a[3] == 2);
}
/* a GEMM site's mixed choices (A = the left operand, B = the right): x A e4m3 B e2m1, y A e2m1 B e4m3, e A e5m2 B e4m3, f A e4m3
   B e5m2, g A e5m2 B e2m1 - A's grid | B's << 4 (1 e4m3, 2 e2m1, 3 e5m2), all on the e4m3 block-scaled mma; 0 any other */
static int mm_grids(char c)
{
    return c == 'x' ? 1 | 2 << 4 : c == 'y' ? 2 | 1 << 4 : c == 'e' ? 3 | 1 << 4 : c == 'f' ? 1 | 3 << 4 : c == 'g' ? 3 | 2 << 4 : 0;
}
/* a block-scaled GEMM's A stored in its format by its producer (the stored-format writer, lowering's K_QST: the producer's map
   fused into it, codes and a scale a 32 along K, rows of K: [1][K][M] channels-last), read back through views: no rounding pass
   over A (emit.c reads the codes as they lie). The forward's and the data gradient's A (rows of K already); a weight gradient's
   A (X^T, K the tokens) would be a transposing pass either way. e4m3 for an e4m3 A, e2m1 packed for both e2m1. Opt-in,
   NWC_GEMM_QA=1: the writer is a kernel of its own and the producer, read by the weight gradient too, stays materialised (f32),
   so a SiLU'd A on a 5090 costs more than the pre-pass it saves (27658x480x1440 e4m3 step 20.0 vs 15.6 ms: the forward GEMM
   0.31 -> 0.25 ms, the writer +0.23, the map and the weight gradient +0.2); it pays once the producer writes both */
static nt_node *qa_wrap(nt_node *a, int f)
{
    const int R = a->rank;
    const int64_t K = a->shape[R - 1], M = nwc_numel(a) / K;
    nt x = nt_reshape(nt_transpose(nt_reshape(a, 2, (int64_t[]){M, K}), 0, 1), 3, (int64_t[]){1, K, M});
    nt q = nwc_quant_store(x, f, 0);
    return nt_reshape(nt_transpose(nt_reshape(q, 2, (int64_t[]){K, M}), 0, 1), R, a->shape);
}
static int qa_fmt(const nt_node *t, char c)
{
    const char *e = getenv("NWC_GEMM_QA");
    const nt_node *a = t->in[0];
    int64_t par;
    if (!e || strcmp(e, "1") || a->rank < 2 || a->shape[a->rank - 1] % 32 || nwc_numel(a) < 4096 || nwc_mm_role(t->a[4], &par) == 2) return 0;
    if (a->op == OP_QUANT || a->op == OP_PERMUTE) return 0;   /* (a stored tensor, a transposed view: as it is) */
    return c == '8' || c == 'x' || c == 'f' ? NT_FMT_MX8 : c == '4' ? NT_FMT_MX4 : 0;
}
/* Emulated 4-bit GEMM operands (site chars m, v: a graph pass rounds both operands, the GEMM then runs bf16; for the 4-bit training
   recipe's accept, not speed): m mx4 (e2m1, a ue8m0 scale 2^ceil(log2(amax / 6)) a 32 along K: the native '4's rule, mxq.inc nwc_mx_e, no value clipped), v nvfp4 (e2m1,
   an e4m3 scale amax / 6 a 16 along K under a per-tensor f32 scale amax / (6 448)). NWC_EMU_SR=1: the gradient operand (a data
   gradient's A, a weight gradient's B: dY) rounded stochastically, u uniform from the index and the value's own bits (so it moves
   step to step). NWC_EMU_HAD=1 (every GEMM) / bwd (the gradients' GEMMs): both operands rotated along K by D H32 / sqrt(32) (Walsh-
   Hadamard, D random signs a site) before rounding: the product is unchanged, a block's outliers spread over its 32 values;
   wgrad: the weight gradients' GEMMs only (the NVFP4 training recipe's RHT). NWC_EMU_HADN=16: a 16-point transform (default 32).
   NWC_EMU_W2D=1 (v): the weight operand (a forward's and a data gradient's B) with one scale a 16 x 16 tile, so the forward and the
   backward round W the same way (the recipe's 2D weight scaling; else a 16 along K, different blocks for W and W^T). */
static nt emu_e2m1(nt y, int sr, uint64_t seed)
{
    nt ay = nt_abs(y);
    nt st = nt_where(nt_lt(ay, nt_const(2)), nt_const(0.5), nt_where(nt_lt(ay, nt_const(4)), nt_const(1), nt_const(2)));
    nt u = nt_const(0.5);
    if (sr) {
        nt r = nt_rand(y->rank, y->shape, seed), d = nt_muls(ay, 4093.171);
        u = nt_add(r, nt_sub(d, nt_floor(d)));
        u = nt_sub(u, nt_floor(u));
    }
    nt q = nt_min(nt_const(6), nt_mul(st, nt_floor(nt_add(nt_div(ay, st), u))));
    return nt_where(nt_lt(y, nt_const(0)), nt_neg(q), q);
}
static nt emu_had(uint64_t seed, int n)   /* D Hn / sqrt(n), [n][n] (n 16 or 32) */
{
    nt i = nt_reshape(nt_cast(nt_arange(n), NT_F32), 2, (int64_t[]){n, 1}), j = nt_reshape(i, 2, (int64_t[]){1, n}), h = nt_const(1);
    for (int b = 0; (1 << b) < n; b++) {
        nt bi = nt_sub(nt_floor(nt_muls(i, 1.0 / (1 << b))), nt_muls(nt_floor(nt_muls(i, 1.0 / (2 << b))), 2));
        nt bj = nt_sub(nt_floor(nt_muls(j, 1.0 / (1 << b))), nt_muls(nt_floor(nt_muls(j, 1.0 / (2 << b))), 2));
        h = nt_mul(h, nt_adds(nt_muls(nt_mul(bi, bj), -2), 1));
    }
    nt d = nt_where(nt_lt(nt_rand(2, (int64_t[]){n, 1}, seed), nt_const(0.5)), nt_const(-1), nt_const(1));
    return nt_muls(nt_mul(d, h), 1 / sqrt((double)n));
}
static nt emu_q(nt x, int nv, int sr, int had, uint64_t seed)   /* x [..., K] (K % 32 == 0), rounded along K */
{
    const int R = x->rank;
    const int64_t K = x->shape[R - 1], B = nv ? 16 : 32;
    int64_t sh[NT_MAXDIM + 1];
    for (int i = 0; i < R - 1; i++) sh[i] = x->shape[i];
    if (had) {
        sh[R - 1] = K / had, sh[R] = had;
        x = nt_reshape(nt_matmul_f32(nt_reshape(x, R + 1, sh), emu_had(nwc_hash(seed, 0x4ad), had)), R, x->shape);
    }
    sh[R - 1] = K / B, sh[R] = B;
    nt xb = nt_reshape(x, R + 1, sh), a = nt_amax(nt_abs(xb), 1u << R, 1), s;
    if (nv) {
        nt g = nt_muls(nt_amax(nt_abs(x), (1u << R) - 1, 1), 1 / (6.0 * 448));
        g = nt_where(nt_lt(nt_const(0), g), g, nt_const(1));
        s = nt_mul(nt_quant(nt_div(nt_muls(a, 1 / 6.0), g), NT_FMT_E4M3), g);
    } else
        s = nt_exp(nt_muls(nt_neg(nt_floor(nt_adds(nt_muls(nt_log(nt_max(nt_muls(a, 1 / 6.0), nt_const(1e-38))), -1 / log(2.0)), 1e-6))), log(2.0)));
    s = nt_where(nt_lt(nt_const(0), s), s, nt_const(1));
    return nt_reshape(nt_mul(emu_e2m1(nt_div(xb, s), sr, seed), s), R, x->shape);
}
static nt emu_q2d(nt x)   /* nvfp4 with a scale a 16 x 16 tile of the last two dims (x [..., N, K], N, K % 16 == 0) */
{
    const int R = x->rank;
    int64_t sh[NT_MAXDIM + 2];
    for (int i = 0; i < R - 2; i++) sh[i] = x->shape[i];
    sh[R - 2] = x->shape[R - 2] / 16, sh[R - 1] = 16, sh[R] = x->shape[R - 1] / 16, sh[R + 1] = 16;
    nt xb = nt_reshape(x, R + 2, sh), a = nt_amax(nt_amax(nt_abs(xb), 1u << (R + 1), 1), 1u << (R - 1), 1);
    nt g = nt_muls(nt_amax(nt_abs(x), (1u << R) - 1, 1), 1 / (6.0 * 448));
    g = nt_where(nt_lt(nt_const(0), g), g, nt_const(1));
    nt s = nt_mul(nt_quant(nt_div(nt_muls(a, 1 / 6.0), g), NT_FMT_E4M3), g);
    s = nt_where(nt_lt(nt_const(0), s), s, nt_const(1));
    return nt_reshape(nt_mul(emu_e2m1(nt_div(xb, s), 0, 0), s), R, x->shape);
}
static void emu_gemm(nt_node *t, char c, ulog *u)
{
    nt_node *A = t->in[0], *B = t->in[1];
    const int ra = A->rank, rb = B->rank;
    if (ra < 2 || rb < 2 || A->shape[ra - 1] % 32) return;
    int64_t par;
    const int ro = nwc_mm_role(t->a[4], &par), nv = c == 'v';
    const char *hs = getenv("NWC_EMU_HAD"), *ss = getenv("NWC_EMU_SR"), *hn = getenv("NWC_EMU_HADN"), *w2 = getenv("NWC_EMU_W2D");
    const int on = hs && (!strcmp(hs, "1") || (!strcmp(hs, "bwd") && ro) || (!strcmp(hs, "wgrad") && ro == 2)), sr = ss && !strcmp(ss, "1");
    const int had = on ? (hn && atoi(hn) == 16 ? 16 : 32) : 0;
    const int w2d = nv && w2 && !strcmp(w2, "1") && ro != 2 && !had && B->shape[rb - 1] % 16 == 0 && B->shape[rb - 2] % 16 == 0;
    const uint64_t seed = nwc_hash(0x5e3b07ull, (uint64_t)t->a[4]);
    setp(u, &t->in[0], emu_q(A, nv, sr && ro == 1, had, seed));
    setp(u, &t->in[1], w2d ? emu_q2d(B) : nt_transpose(emu_q(nt_transpose(B, rb - 2, rb - 1), nv, sr && ro == 2, had, seed), rb - 2, rb - 1));
}
static nt_node *through(nt_node *t, const char *as)
{
    while (dropped(t, as)) t = t->in[0];
    return t;
}
/* the graph as the choice has it (u: logged, to be undone); roots rewritten in place */
/* NWC_GEMM_QA_WG=1 (with NWC_GEMM_QA=1): the weight gradient of a GEMM whose A its producer stores reads that stored copy
   (decoded, then rounded along the tokens by its pre-pass) where it read A, through its views: A's only reader is then the
   writer, which fuses the producer's map - no f32 A materialised. A numerics choice (the wgrad's X rounded twice) */
static void qa_wg(nt_node *const *v, size_t n, int64_t site, const nt_node *a, nt_node *w, ulog *u)
{
    const char *e = getenv("NWC_GEMM_QA_WG");
    if (!e || strcmp(e, "1")) return;
    for (size_t i = 0; i < n; i++) {
        int64_t par;
        nt_node *m = v[i];
        if (m->op != OP_MATMUL || m->a[4] <= 0 || nwc_mm_role(m->a[4], &par) != 2 || par != site) continue;
        for (int k = 0; k < m->nin; k++)
            for (nt_node *q = m, **ed = &m->in[k]; *ed;) {
                if (*ed == a) { setp(u, ed, w); break; }
                if (((*ed)->op != OP_RESHAPE && (*ed)->op != OP_PERMUTE) || (*ed)->nin != 1) break;
                q = *ed, ed = &q->in[0];
            }
    }
}
static void apply(const char *as, int nr, nt_node **roots, ulog *u)
{
    size_t n, nn, nas = strlen(as);
    nt_node *const *v = nwc_step_nodes(&n);
    nt_node **em = nullptr;
    int nem = 0, cem = 0;
    for (size_t i = 0; i < n; i++) {
        nt_node *t = (v = nwc_step_nodes(&nn))[i];   /* (re-read: nodes made here may move the list) */
        for (int k = 0; k < t->nin; k++)
            if (dropped(t->in[k], as)) setp(u, &t->in[k], through(t->in[k], as));
        if (t->a[4] <= 0 || t->a[4] > (int64_t)nas || !(t->op == OP_QUANT || t->op >= OP_CONV || t->op == OP_MATMUL)) continue;
        const char c = as[t->a[4] - 1];
        if (t->op == OP_QUANT && !dropped(t, as)) {
            const int f = c == 'b' ? NT_FMT_BF16 : c == '4' ? NT_FMT_MX4 : NT_FMT_MX8;
            seti(u, &t->a[0], f);
            if (f == NT_FMT_BF16) seti(u, &t->a[2], 0);
            /* NWC_SR4=1: a site set e2m1 rounds stochastically, the forward's stores too (NWC_ACT_SR seeds gradients only); seeded
               by the site, the same every step */
            const int sr4 = getenv("NWC_SR4") && !strcmp(getenv("NWC_SR4"), "1");
            if (sr4 && f == NT_FMT_MX4 && !t->a[2] && t->a[1] && t->a[3] != 2) seti(u, &t->a[2], (int64_t)(nwc_hash(0x5eed4f4ull, (uint64_t)t->a[4]) | 1));
        } else if (t->op == OP_MATMUL && (c == 'm' || c == 'v')) {   /* (emulated 4-bit: the operands rounded once the walk is done) */
            seti(u, &t->a[5], NWC_W_BF16), seti(u, &t->a[1], 0), seti(u, &t->a[6], 0);
            if (nem == cem) em = realloc(em, (size_t)(cem = cem ? 2 * cem : 64) * sizeof *em);
            em[nem++] = t;
        } else if (t->op == OP_MATMUL) {   /* the block-scaled GEMM: 8 e4m3, 4 e2m1, else bf16 (lower.c gmx); a[6] its SR seed */
            const char *sr = getenv("NWC_ACT_SR");
            const int gr = mm_grids(c);   /* (a mixed choice: A's and B's grids, a[1]; e4m3 codes, the e4m3 mma) */
            seti(u, &t->a[5], c == '8' || gr ? NWC_W_E4M3 : c == '4' ? NWC_W_DEF : c == 'n' ? NWC_W_NV4 : NWC_W_BF16);   /* (n: nvfp4, emit.c gemm_nv) */
            seti(u, &t->a[1], gr);
            const int qf = qa_fmt(t, c);
            if (qf) {
                nt_node *a = t->in[0], *w = qa_wrap(a, qf);
                setp(u, &t->in[0], w);
                qa_wg(nwc_step_nodes(&nn), n, t->a[4], a, w, u);
            }
            seti(u, &t->a[6], (c == '8' || c == '4' || c == 'n' || gr) && sr && strcmp(sr, "0") ? (int64_t)(nwc_hash(0x6e3d1a77ull, (uint64_t)t->a[4]) | 1) : 0);
        } else if (t->op == OP_ATTN)   /* the fp8 flash-attention forward at 4 (q, k e4m3 a row's 32; p e4m3), else bf16 */
            seti(u, &t->a[5], c == '4');
        else if (t->op == OP_CONV || t->op == OP_CONV_BWD_DATA || t->op == OP_CONV_BWD_WEIGHT) {
            seti(u, &t->a[5], c == 'b' ? NWC_W_BF16 : c == 'f' ? NWC_W_F32 : c == '8' ? NWC_W_E4M3 : NWC_W_DEF);
            /* (a conv weight at 4 is e2m1 only on an e2m1 input, the kind::mxf4 mma; with an e4m3 or bf16 one it takes the input's
               format: W4A8 is not built - a7da's ink A/B, "* 8.8.4" identical to "* 8.8.8". Said, not silent) */
            if (c == '4' && t->op != OP_CONV_BWD_WEIGHT) {
                const nt_node *x = t->in[0];
                const char xc = x->op == OP_QUANT && x->a[4] > 0 && x->a[4] <= (int64_t)nas ? as[x->a[4] - 1] : 0;
                static int said;
                if (xc != '4' && !said++)
                    fprintf(stderr, "nwc prec: a conv weight site at 4 (site %lld) whose input is not at 4 ('%c') takes the input's format: 4-bit "
                                    "weights with 8-bit or bf16 activations (W4A8) are not built\n", (long long)t->a[4], xc ? xc : '-');
            }
            /* the weight gradient on the block-scaled mma (graph.c wg_mx, NWC_ACT's without NWC_PREC; its kernel rounds x and g
               itself, x need not be stored): the weight site at 4 e2m1, at 8 e4m3 when its input is stored MX (8 with an f32 input is
               the reference's bf16 operand), where the mma takes the geometry (nwc_wg_mx_ok); g rounded stochastically under
               NWC_ACT_SR, seeded by the site's number (a node id differs run to run: joint_search's cached run). Else bf16 (the winding decoder's 32-channel wgrads at 192^3: about 27 ms a step on the PRO 4500) */
            if (t->op == OP_CONV_BWD_WEIGHT) {
                const nt_node *x = t->in[0];
                const int64_t fx = x->op == OP_QUANT && x->a[4] > 0 && !dropped(x, as) ? x->a[0] : 0;
                int64_t wf = c == '4' ? NT_FMT_MX4 : c == '8' && (fx == NT_FMT_MX4 || fx == NT_FMT_MX8 || nwc_conv_fp8()) ? NT_FMT_MX8 : 0;
                if (getenv("NWC_WGQ_WHY"))   /* (why a weight gradient is or is not on the block-scaled mma) */
                    fprintf(stderr, "nwc wgq: site %lld '%c' x [%lld,%lld,%lld,%lld,%lld]%s fmt %lld cv %d%d%d/%d%d%d/%d%d%d g%d r%d w%lld co %lld -> %s\n", (long long)t->a[4], c, (long long)x->shape[0],
                            (long long)x->shape[1], (long long)x->shape[2], (long long)x->shape[3], (long long)x->shape[4], x->op == OP_QUANT ? " quant" : "",
                            (long long)fx, t->cv[0], t->cv[1], t->cv[2], t->cv[3], t->cv[4], t->cv[5], t->cv[6], t->cv[7], t->cv[8], t->cv[9], t->cv[10],
                            (long long)t->shape[2], (long long)t->in[1]->shape[1], wf && nwc_wg_mx_ok(t) ? "wgq" : wf ? "bf16 (geometry)" : "bf16");
                if (wf && !nwc_wg_mx_ok(t)) wf = 0;
                const char *sr = getenv("NWC_ACT_SR");
                seti(u, &t->a[6], wf);
                seti(u, &t->a[7], wf && sr && strcmp(sr, "0") ? (int64_t)(nwc_hash(0x3a6f00d5ull, (uint64_t)t->a[4]) | 1) : 0);
                /* on the block-scaled mma the prep evaluates g once a position: grad.c's bf16 store of g (NWC_WG_GSTORE, for the bf16
                   direct kernel's per-16-channel re-evaluation) is a kernel and a round trip for nothing; its readers read g.
                   NWC_WGQ_GSTORE=1: kept */
                const nt_node *g = t->in[1];
                const char *gk = getenv("NWC_WGQ_GSTORE");
                if (wf && !(gk && !strcmp(gk, "1")) && g->op == OP_QUANT && g->a[0] == NT_FMT_BF16 && g->a[1] == 2 && g->a[4] <= 0)
                    setp(u, &t->in[1], g->in[0]);
                /* (a site of g's left at f32: its expression, stored for this reader as grad.c does without sites) */
                else if (!wf && nwc_wg_gexpr(t)) setp(u, &t->in[1], nwc_quant_store(t->in[1], NT_FMT_BF16, 0));
            }
        }
    }
    for (int i = 0; i < nem; i++) emu_gemm(em[i], as[em[i]->a[4] - 1], u);   /* (new nodes: after the walk over the step's nodes) */
    free(em);
    for (int r = 0; r < nr; r++)
        if (dropped(roots[r], as)) setp(u, &roots[r], through(roots[r], as));
    /* one tensor stored twice in one format - a site each conv reading it (graph.c nt_conv): full WSM's 192^3 decoder concat,
       read by its block's 3^3 conv and its 1^3 skip, stored by two identical kernels, 25.6 ms each a window on an RTX 5060 Ti -
       is stored once: its readers read the first. A staged rounding too (a[3] 2: each conv's staging rounds the expression; the
       same values, and lower.c may store it once for both). NWC_PREC_DEDUP=0: not */
    const char *dd = getenv("NWC_PREC_DEDUP");   /* (=0: not) */
    if (dd && !strcmp(dd, "0")) return;
    v = nwc_step_nodes(&nn);
    nt_node **qs = malloc((nn + 1) * sizeof *qs);
    size_t nq = 0;
    for (size_t i = 0; i < nn; i++)
        if (v[i]->op == OP_QUANT && v[i]->a[1] && !v[i]->a[2] && !dropped(v[i], as)) qs[nq++] = v[i];
    for (size_t i = 0; i < nn && nq > 1; i++) {
        nt_node *t = v[i];
        for (int k = 0; k < t->nin; k++) {
            nt_node *q = t->in[k];
            if (q->op != OP_QUANT || !q->a[1] || q->a[2] || dropped(q, as)) continue;
            for (size_t j = 0; j < nq && qs[j] != q; j++)
                if (qs[j]->in[0] == q->in[0] && qs[j]->a[0] == q->a[0] && qs[j]->a[1] == q->a[1] && qs[j]->a[3] == q->a[3] && qs[j]->a[5] == q->a[5] &&
                    qs[j]->dt == q->dt) {
                    setp(u, &t->in[k], qs[j]);
                    break;
                }
        }
    }
    free(qs);
}
void nwc_prec_apply(const char *as, int nr, nt_node **roots, void *u) { apply(as, nr, roots, u); }

/* ---- trials ---- */
struct ptrial {
    int nr, nout;
    nt_node **roots, **targets;
    int *kinds, *perm;  /* perm[i]: the step's root at trial root i */
    float **dst;
    int64_t *len, olen;
    int np;            /* assigned parameters, their values at the search's start */
    nt_node **par;
    float **saved;
    int train, Ks, Ka; /* steps a training A/B runs, those it compares */
    float *ro, *co;    /* the reference's outputs, the last run's */
    double d0, lim;
};
typedef ptrial trial;

static void restore(const trial *T)
{
    for (int i = 0; i < T->np; i++) {
        memcpy(nwc_param_host(T->par[i]), T->saved[i], (size_t)nwc_numel(T->par[i]) * sizeof(float));
        nwc_param_host_written(T->par[i]);
    }
}
static nt_node **applied(const trial *T, nt_node *const *rr, const char *as, ulog *u)
{
    nt_node **r = malloc((size_t)T->nr * sizeof *r);
    memcpy(r, rr ? rr : T->roots, (size_t)T->nr * sizeof *r);
    apply(as, T->nr, r, u);
    return r;
}
/* a program of the graph under the choice */
jprog *nwc_ptrial_build(trial *T, nt_node *const *rr, const char *as, int sched)
{
    ulog u = {0};
    nt_node **r = applied(T, rr, as, &u);
    jprog *p = nwc_jit_trial_sched(T->nr, r, T->kinds, T->targets, sched);
    undo(&u);
    free(r);
    return p;
}
double nwc_ptrial_time(trial *T, jprog *p, nt_node *const *rr, const char *as)
{
    ulog u = {0};
    nt_node **r = applied(T, rr, as, &u);
    const double t = nwc_jit_time(p, T->nr, r);
    undo(&u);
    free(r);
    restore(T);
    return t;
}
static jprog *build_as(trial *T, const char *as) { return nwc_ptrial_build(T, nullptr, as, 0); }
static double time_as(trial *T, jprog *p, const char *as) { return nwc_ptrial_time(T, p, nullptr, as); }
/* K steps from the saved parameters, every output of every step into o (K x the outputs' floats) */
static void run_rr(trial *T, jprog *p, nt_node *const *rr, const char *as, int K, float *o)
{
    ulog u = {0};
    nt_node **r = applied(T, rr, as, &u);
    restore(T);
    for (int s = 0; s < K; s++) {
        nwc_jit_exec(p, T->nr, r, T->kinds, T->targets, T->dst);
        for (int i = 0; i < T->nout; i++) memcpy(o, T->dst[i], (size_t)T->len[i] * sizeof *o), o += T->len[i];
    }
    undo(&u);
    free(r);
    restore(T);
}
/* the deviation of a run from the reference's: each output averaged over the last half of the steps (the loss the short
   training reached; the first steps' losses jitter, Adam's early steps being near sign steps), the largest relative RMS
   difference */
static double dev(const trial *T, int K, const float *a, const float *ref)
{
    int64_t olen = 0;
    for (int i = 0; i < T->nout; i++) olen += T->len[i];
    double d = 0;
    for (int i = 0, off = 0; i < T->nout; off += (int)T->len[i], i++) {
        double e = 0, m = 0;
        for (int64_t j = 0; j < T->len[i]; j++) {
            double x = 0, y = 0;
            for (int s = K / 2; s < K; s++) x += a[s * olen + off + j], y += ref[s * olen + off + j];
            e += (x - y) * (x - y), m += y * y;
        }
        const double r = !isfinite(e) ? INFINITY : sqrt(e) / fmax(sqrt(m), 1e-30);
        if (!(r <= d)) d = r;
    }
    return d;
}

/* a sample of x for the calibration: whole channel runs (the MX blocks), batch 0, a slab of depth of ~2^18 elements */
static nt sample(nt x)
{
    int64_t a[NT_MAXDIM] = {0}, b[NT_MAXDIM];
    for (int i = 0; i < x->rank; i++) b[i] = x->shape[i];
    if (x->rank < 3 || x->op == OP_PARAM) return x;
    b[0] = 1;
    int64_t in = 1;
    for (int i = 3; i < x->rank; i++) in *= x->shape[i];
    int64_t dd = (1 << 18) / (x->shape[1] * in);
    dd = dd < 1 ? 1 : dd > x->shape[2] ? x->shape[2] : dd;
    a[2] = (x->shape[2] - dd) / 2, b[2] = a[2] + dd;
    return nt_slice(x, a, b);
}
static double qerr(const nt_node *s, const float *x, int fmt, int sr)
{
    const int64_t n = nwc_numel(s);
    double *xv = malloc((size_t)n * sizeof *xv), *o = malloc((size_t)n * sizeof *o), e = 0, m = 0;
    for (int64_t i = 0; i < n; i++) xv[i] = x[i];
    nt_node q = {.op = OP_QUANT, .rank = s->rank};
    memcpy(q.shape, s->shape, sizeof q.shape);
    q.a[0] = fmt, q.a[1] = 2, q.a[2] = sr ? 0x5eed5eed : 0;
    nwc_ref_quant_store(&q, xv, o);
    for (int64_t i = 0; i < n; i++) e += (o[i] - xv[i]) * (o[i] - xv[i]), m += xv[i] * xv[i];
    free(xv), free(o);
    return m > 0 ? sqrt(e / m) : 0;
}

/* ---- estimates of better MX quantisers, from a site's calibration sample (blocks of 32 along axis 1; round to nearest, saturating):
   the ceil scale (the codecs' rule), the better of the ceil scale and half of it (each block's, by its squared error), a
   normalised 32-point Walsh-Hadamard rotation of each whole block first (QuaRot-style: folded into a conv's weights, it spreads a
   block's outliers), and both. Errors relative RMS, as qerr's (the rotation is orthonormal: the same in either domain) ---- */
static double grid_round(double y, int f4)
{
    const double a = fabs(y), sg = y < 0 ? -1 : 1;
    if (f4) {
        static const double g[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
        double b = 0;
        for (int i = 0; i < 8; i++)
            if (fabs(a - g[i]) < fabs(a - b)) b = g[i];
        return sg * b;
    }
    if (a >= 448) return sg * 448;
    int e;
    frexp(a, &e);
    e = e - 1 < -6 ? -6 : e - 1;
    const double st = ldexp(1, e - 3);
    return sg * fmin(448, nearbyint(a / st) * st);
}
static double blk_err(const double *v, int n, int f4, int best, double *out)
{
    double am = 0;
    for (int i = 0; i < n; i++) am = fmax(am, fabs(v[i]));
    if (am == 0) return 0;
    const int e = (int)ceil(log2(am / (f4 ? 6.0 : 448.0)));
    double be = INFINITY;
    for (int k = 0; k <= best; k++) {
        const double sc = ldexp(1, e - k);
        double er = 0;
        for (int i = 0; i < n; i++) {
            const double q = grid_round(v[i] / sc, f4) * sc;
            er += (q - v[i]) * (q - v[i]);
        }
        be = fmin(be, er);
    }
    (void)out;
    return be;
}
static void fwht32(double *v)
{
    for (int h = 1; h < 32; h *= 2)
        for (int i = 0; i < 32; i += 2 * h)
            for (int j = i; j < i + h; j++) {
                const double a = v[j], b = v[j + h];
                v[j] = a + b, v[j + h] = a - b;
            }
    for (int i = 0; i < 32; i++) v[i] *= 0.17677669529663687;   /* 1 / sqrt(32) */
}
static void mx_est(const nt_node *s, const float *x, double alt[8])
{
    const int64_t C = s->rank > 1 ? s->shape[1] : 1, outer = s->shape[0];
    int64_t in = 1;
    for (int i = 2; i < s->rank; i++) in *= s->shape[i];
    double e[8] = {0}, m = 0, v[32];
    for (int64_t o = 0; o < outer; o++)
        for (int64_t p = 0; p < in; p++)
            for (int64_t c0 = 0; c0 < C; c0 += 32) {
                const int n = C - c0 < 32 ? (int)(C - c0) : 32;
                for (int i = 0; i < n; i++) v[i] = x[(o * C + c0 + i) * in + p], m += v[i] * v[i];
                for (int f = 0; f < 2; f++) e[4 * f] += blk_err(v, n, f, 0, nullptr), e[4 * f + 1] += blk_err(v, n, f, 1, nullptr);
                if (n == 32) fwht32(v);
                for (int f = 0; f < 2; f++) e[4 * f + 2] += blk_err(v, n, f, 0, nullptr), e[4 * f + 3] += blk_err(v, n, f, 1, nullptr);
            }
    for (int i = 0; i < 8; i++) alt[i] = m > 0 ? sqrt(e[i] / m) : 0;
}

static char *dupas(const char *s) { return strcpy(malloc(strlen(s) + 1), s); }

/* the trial graph: kind 2 (nt_read) as plain outputs, every output into a buffer of its own; outputs first (the A/B compares
   them), assignments after */
trial *nwc_ptrial_new(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets)
{
    trial *T = calloc(1, sizeof *T);
    T->nr = nr;
    T->roots = malloc((size_t)nr * sizeof *T->roots), T->targets = calloc((size_t)nr, sizeof *T->targets);
    T->kinds = calloc((size_t)nr, sizeof *T->kinds), T->dst = calloc((size_t)nr, sizeof *T->dst), T->perm = calloc((size_t)nr, sizeof *T->perm);
    T->len = calloc((size_t)nr, sizeof *T->len), T->par = calloc((size_t)nr, sizeof *T->par), T->saved = calloc((size_t)nr, sizeof *T->saved);
    int m = 0;
    for (int pass = 0; pass < 2; pass++)
        for (int i = 0; i < nr; i++)
            if ((kinds[i] == 1) == pass) T->perm[m] = i, T->roots[m] = roots[i], T->targets[m] = targets ? targets[i] : nullptr, T->kinds[m++] = pass;
    for (int i = 0; i < nr; i++)
        if (T->kinds[i] == 1) {
            T->train = 1;
            nt_node *p = T->targets[i];
            T->par[T->np] = p, T->saved[T->np] = malloc((size_t)nwc_numel(p) * sizeof(float));
            memcpy(T->saved[T->np++], nwc_param_host(p), (size_t)nwc_numel(p) * sizeof(float));
        }
    for (int i = 0; i < nr && T->kinds[i] == 0; i++) T->nout++, T->len[i] = nwc_numel(T->roots[i]), T->dst[i] = malloc((size_t)T->len[i] * sizeof(float));
    for (int i = 0; i < T->nout; i++) T->olen += T->len[i];
    T->Ks = T->train ? (int)envf("NWC_PREC_STEPS", 8) : 1;
    T->ro = malloc((size_t)(T->Ks * T->olen + 1) * sizeof *T->ro), T->co = malloc((size_t)(T->Ks * T->olen + 1) * sizeof *T->co);
    return T;
}
void nwc_ptrial_free(trial *T)
{
    restore(T);
    for (int i = 0; i < T->np; i++) free(T->saved[i]);
    for (int i = 0; i < T->nout; i++) free(T->dst[i]);
    free(T->ro), free(T->co), free(T->roots), free(T->targets), free(T->kinds), free(T->perm), free(T->dst), free(T->len), free(T->par), free(T->saved), free(T);
}
void nwc_ptrial_order(const trial *T, nt_node *const *roots, nt_node **out)
{
    for (int i = 0; i < T->nr; i++) out[i] = roots[T->perm[i]];
}

/* 1. calibration: the all-f32 graph with the sites' samples (and the weight operands) as outputs */
int nwc_prec_calibrate(trial *T, nt_node *const *rr, site *S, int ns, double gb[2])
{
    const double budget = envf("NWC_PREC_BUDGET", 0.2);
    const char *sre = getenv("NWC_ACT_SR");
    const int srn = sre && *sre && strcmp(sre, "0"), nr = T->nr;
    char *ref = nwc_prec_ref(S, ns);
    trial C = *T;
    C.roots = malloc((size_t)(nr + ns) * sizeof *C.roots), C.targets = calloc((size_t)(nr + ns), sizeof *C.targets);
    C.kinds = calloc((size_t)(nr + ns), sizeof *C.kinds), C.dst = calloc((size_t)(nr + ns), sizeof *C.dst);
    memcpy(C.roots, rr ? rr : T->roots, (size_t)nr * sizeof *C.roots), memcpy(C.targets, T->targets, (size_t)nr * sizeof *C.targets);
    memcpy(C.kinds, T->kinds, (size_t)nr * sizeof *C.kinds), memcpy(C.dst, T->dst, (size_t)nr * sizeof *C.dst);
    ulog u = {0};
    apply(ref, nr, C.roots, &u);
    nt_node **smp = calloc((size_t)ns, sizeof *smp);
    float **sv = calloc((size_t)ns, sizeof *sv);
    for (int i = 0; i < ns; i++) {
        if (!S[i].t) continue;
        nt_node *x = S[i].kind == S_W ? S[i].t->in[1] : through(S[i].t->in[0], ref);
        smp[i] = S[i].kind == S_W ? x : sample(x);   /* (a weight whole: small, its blocks along axis 1) */
        if (smp[i]->op == OP_PARAM) sv[i] = nwc_param_host(smp[i]);   /* (leaves are read, not run) */
        else if (smp[i]->op == OP_INPUT && smp[i]->dt == NT_F32) sv[i] = smp[i]->raw;
        else C.roots[C.nr] = smp[i], C.dst[C.nr] = sv[i] = malloc((size_t)nwc_numel(smp[i]) * sizeof(float)), C.nr++;
    }
    const int fits = nwc_jit_trial_fits(C.nr, C.roots, C.kinds, C.targets, 0, gb);
    if (!fits) undo(&u);
    jprog *p = fits ? nwc_jit_trial(C.nr, C.roots, C.kinds, C.targets) : nullptr;
    if (!fits) goto out;
    restore(T);
    nwc_jit_exec(p, C.nr, C.roots, C.kinds, C.targets, C.dst);
    nwc_jit_drop(p);
    undo(&u);
    restore(T);
    for (int i = 0; i < ns; i++) {
        const float *x = sv[i];
        site *s = &S[i];
        if (!s->t) continue;
        if (getenv("NWC_PREC_EST") && strcmp(getenv("NWC_PREC_EST"), "0")) mx_est(smp[i], x, s->alt);   /* (the estimates: NWC_PREC_EST=1) */
        if (s->kind == S_W) {   /* e4m3 / e2m1 per 32 input channels (the block-scaled mma's) */
            s->err[1] = qerr(smp[i], x, NT_FMT_BF16, 0), s->err[2] = qerr(smp[i], x, NT_FMT_MX8, 0);
            s->err[3] = qerr(smp[i], x, NT_FMT_MX4, 0);
            s->p = s->err[3] <= budget ? '4' : s->err[2] <= budget ? '8' : 'b';
        } else {
            const int g = s->kind == S_GRAD || s->kind == S_SGRAD;
            s->err[1] = qerr(smp[i], x, NT_FMT_BF16, 0), s->err[2] = qerr(smp[i], x, NT_FMT_MX8, g && srn);
            s->err[3] = qerr(smp[i], x, NT_FMT_MX4, g && srn);
            s->p = 'f';
            for (int f = 3; f >= 1 && s->p == 'f'; f--)
                if (s->err[f] <= budget && !(f == 1 && (s->kind == S_SACT || s->kind == S_SGRAD))) s->p = lvc[f];
        }
    }
out:
    for (int i = nr; i < C.nr; i++) free(C.dst[i]);
    free(sv), free(smp), free(C.roots), free(C.targets), free(C.kinds), free(C.dst), free(ref);
    return fits;
}
/* 2. candidates */
/* a site's voxels: its tensor's (a weight site: its conv's output) extent past the batch and channel axes */
static int64_t site_vox(const site *s)
{
    const nt_node *t = s->t;
    if (!t || t->rank < 3 || t->op == OP_ATTN || t->op == OP_MATMUL) return 0;
    int64_t v = 1;
    for (int d = 2; d < t->rank; d++) v *= t->shape[d];
    return v;
}
static int64_t numel(const nt_node *t)
{
    int64_t v = 1;
    for (int d = 0; d < t->rank; d++) v *= t->shape[d];
    return v;
}
/* the stored sites (activations, gradients) read mostly by map-sized reductions (keep[i] 1): the reductions whose output is at
   least 1/256 of what they read (a reduction over one spatial axis, ink9um's depth fusion: sum and amax over z), reached from
   the site through movement and elementwise ops (a staged operand counts as its conv), as many as the convs, GEMMs and
   attentions so reached or more. Such a reduction
   decodes a low-precision site one element at a time (13x its memory floor at fp8 on reader-v3's 2.5M-voxel stem, plus the
   quantise kernel: that level 19% slower at fp8 though its conv ran faster). bf16 there is no cure: that site alone at bf16
   ran 38% slower than auto (722 against 523 ms in kernels), the level at fp8 without it 3% (539). So the search's candidates
   keep such a site f32, auto's inference format and the baseline's (NWC_PREC_MAPRED=0: not).
   A norm's statistics (output a value per channel or group) are no such reduction. Returns the sites kept. */
static int map_read(const site *S, int ns, char *keep)
{
    memset(keep, 0, (size_t)ns);
    const char *e = getenv("NWC_PREC_MAPRED");
    if (e && !strcmp(e, "0")) return 0;
    size_t n;
    nt_node *const *v = nwc_step_nodes(&n);
    if (!n || !ns) return 0;
    uint64_t lo = UINT64_MAX, top = 0;
    for (size_t i = 0; i < n; i++) top = v[i]->id > top ? v[i]->id : top, lo = v[i]->id < lo ? v[i]->id : lo;
    int *from = malloc(((size_t)(top - lo) + 1) * sizeof *from), *R = calloc((size_t)ns, sizeof *R), *G = calloc((size_t)ns, sizeof *G);
    for (size_t i = 0; i <= top - lo; i++) from[i] = -1;
#define FROM(u) ((u)->id >= lo && (u)->id <= top ? from[(u)->id - lo] : -1)
    for (size_t i = 0; i < n; i++) {   /* (creation order: a node's inputs first) */
        nt_node *t = v[i];
        int s = -1;
        for (int k = 0; k < t->nin && s < 0; k++) s = FROM(t->in[k]);
        if (t->op == OP_QUANT && t->a[4] > 0 && t->a[4] <= ns && S[t->a[4] - 1].kind != S_W) {
            const int k = S[t->a[4] - 1].kind;
            if (s >= 0 && (k == S_SACT || k == S_SGRAD)) G[s]++;   /* (a staged operand: its conv reads the stored site) */
            from[t->id - lo] = (int)t->a[4] - 1;
            continue;
        }
        if (s < 0) continue;
        if ((t->op >= OP_NEG && t->op <= OP_WHERE && t->op != OP_QUANT) || (t->op >= OP_RESHAPE && t->op <= OP_FLIP)) from[t->id - lo] = s;
        else if (t->op == OP_SUM || t->op == OP_AMAX) R[s] += numel(t) * 256 >= numel(t->in[0]);
        else if (t->op >= OP_MATMUL) G[s]++;
    }
#undef FROM
    int nk = 0;
    for (int i = 0; i < ns; i++)
        if (R[i] && R[i] >= G[i]) keep[i] = 1, nk++;
    free(from), free(R), free(G);
    return nk;
}
void nwc_prec_cands(const site *S, int ns, const char *head, char *cand[NWC_PREC_NC])
{
    char *mr = malloc((size_t)ns + 1);
    map_read(S, ns, mr);
    int64_t full = 0;   /* (the full resolution: candidate 7 keeps its sites) */
    for (int i = 0; i < ns; i++) full = site_vox(&S[i]) > full ? site_vox(&S[i]) : full;
    for (int c = 0; c < NWC_PREC_NC; c++) {
        cand[c] = malloc((size_t)ns + 1), cand[c][ns] = 0;
        for (int i = 0; i < ns; i++) {
            const site *s = &S[i];
            const int g = s->kind == S_GRAD || s->kind == S_SGRAD;
            if (head && head[i]) { cand[c][i] = s->kind == S_W ? 'b' : 'f'; continue; }
            /* 7: fp8 (as 1) but the sites at the full resolution kept (the winding model: its 96^3 stem level and decoder levels
               took fp8's deviation from 25x bf16's to 3-7x on band, normal, embedding, phase; the coarse levels, tokens and
               refiners fp8 changed little) */
            if (c == 7 && full > 0 && site_vox(s) == full) { cand[c][i] = s->kind == S_W ? 'b' : 'f'; continue; }
            if (c >= 5) {   /* the post-norm operands: stored tensors bf16, the staged norm + activation fp8 (5) or mx4 (6) */
                /* (stored f32 they cost 4 bytes where bf16 storage costs 2: k:ff8f8 12-19% slower than bf16 alone on ift3, ufsm_tiny,
                   restore, PRO 4500; the convs there are bound by the bytes staged) */
                const int l = s->kind == S_ACT || s->kind == S_GRAD ? 1 : s->kind == S_SGRAD ? 2 : c == 5 ? 2 : 3;
                const int m = lvl(s->kind == S_W && s->p == 'b' ? 'b' : s->p) < l ? lvl(s->p) : l;
                cand[c][i] = s->kind == S_W ? (m >= 3 ? '4' : m == 2 ? '8' : 'b') : m == 1 && (s->kind == S_SACT || s->kind == S_SGRAD) ? 'f' : lvc[m];
                continue;
            }
            if (s->kind == S_W) { cand[c][i] = c == 2 ? 'b' : (c < 2 || c == 7) && s->p == '4' ? '8' : s->p; continue; }   /* (fp4 uncapped) */
            /* caps: 0 bf16, 1 fp8, 2 fp8 with bf16 weights, 3 gradients at fp8, 4 none; 5, 6 above; 7 as 1 */
            const int cap = c == 0 ? 1 : c <= 2 || c == 7 ? 2 : c == 3 && g ? 2 : 3;
            const int l = lvl(s->p) < cap ? lvl(s->p) : cap;
            cand[c][i] = (s->kind == S_SACT || s->kind == S_SGRAD) && l == 1 ? 'f' : lvc[l];
        }
    for (int i = 0; i < ns; i++)   /* (read by map-sized reductions: the baseline's f32, auto's inference format) */
        if (mr[i]) cand[c][i] = 'f';
    }
    free(mr);
}
/* 3. the f32 reference, K steps twice: a short training that does not reproduce itself (the device's atomics, a chaotic net)
   compares fewer steps: the most, halving, whose f32 runs agree within tol / 2 (a run's first k steps are the k-step run) */
/* The second f32 run starts from the parameters rounded to bf16: a deterministic device reproduces its run bit for bit, and a
   chaotic short training (ultra's random labels: f32's loss 1.099 -> 2.07 by step 8) then compared the steps where any
   difference explodes, which every format failed (bf16 too, 5e-2). A format-sized perturbation of the start shows the steps
   whose loss still depends smoothly on the start (NWC_PREC_PERTURB=0: none) */
static void perturb(trial *T, float **keep)
{
    for (int i = 0; i < T->np; i++) {
        const int64_t n = nwc_numel(T->par[i]);
        keep[i] = T->saved[i], T->saved[i] = malloc((size_t)n * sizeof(float));
        for (int64_t j = 0; j < n; j++) {
            uint32_t b;
            memcpy(&b, &keep[i][j], 4);
            if ((b & 0x7f800000u) != 0x7f800000u) b = (b + 0x7fffu + (b >> 16 & 1)) & 0xffff0000u;
            memcpy(&T->saved[i][j], &b, 4);
        }
    }
}
/* the reference's deviation from itself on weights rounded to bf16 (a format-sized step: its noise at its precision) */
static double perturbed_dev(trial *T, jprog *p, const char *as)
{
    float **keep = calloc((size_t)T->np + 1, sizeof *keep);
    perturb(T, keep);
    restore(T);
    run_rr(T, p, nullptr, as, T->Ks, T->co);
    const double d = dev(T, T->Ka, T->co, T->ro);
    for (int i = 0; i < T->np; i++) free(T->saved[i]), T->saved[i] = keep[i];
    free(keep), restore(T);
    return d;
}
void nwc_ptrial_reference(trial *T, jprog *p, nt_node *const *rr, const char *ref)
{
    const double tol = envf("NWC_PREC_TOL", 0.01);
    run_rr(T, p, rr, ref, T->Ks, T->ro);
    const int pt = T->train && envf("NWC_PREC_PERTURB", 1) != 0;
    float **keep = pt ? calloc((size_t)T->np + 1, sizeof *keep) : nullptr;
    if (pt) perturb(T, keep);
    run_rr(T, p, rr, ref, T->Ks, T->co);   /* (f32 against itself: the device's own nondeterminism, atomics; a perturbed start) */
    if (pt) {
        for (int i = 0; i < T->np; i++) free(T->saved[i]), T->saved[i] = keep[i];
        free(keep), restore(T);
    }
    int Ka = T->Ks;
    while (Ka > 1 && dev(T, Ka, T->co, T->ro) > tol / 2) Ka /= 2;
    T->Ka = Ka, T->d0 = dev(T, Ka, T->co, T->ro), T->lim = fmax(tol, 2 * T->d0);
}
/* a candidate's deviation: a reduced-precision training is noisier than f32's own (a value near a format's rounding boundary
   flips with the device's nondeterminism, and the flip grows): one run near the limit passes or fails by chance (ift3: all-mx4
   measured 8.6e-3, 1.18e-2, 1.29e-2 against 1e-2 in three processes). So a run within the upper half of the limit is repeated
   up to twice (NWC_PREC_REPEAT) and the largest deviation counts: a candidate passes near its limit only when it passes every
   time (never looser than one run) */
double nwc_ptrial_dev(trial *T, jprog *p, nt_node *const *rr, const char *as)
{
    run_rr(T, p, rr, as, T->Ks, T->co);
    double d = dev(T, T->Ka, T->co, T->ro);
    for (int k = (int)envf("NWC_PREC_REPEAT", 2); k > 0 && d > T->lim / 2 && d <= T->lim; k--) {
        run_rr(T, p, rr, as, T->Ks, T->co);
        d = fmax(d, dev(T, T->Ka, T->co, T->ro));
    }
    return d;
}
/* the reference outputs: their size in floats; copied out, in; rerun from another program (the same tolerance) */
size_t nwc_ptrial_ref_size(const trial *T) { return (size_t)(T->Ks * T->olen + 1); }
void nwc_ptrial_ref_get(const trial *T, float *dst) { memcpy(dst, T->ro, nwc_ptrial_ref_size(T) * sizeof *dst); }
void nwc_ptrial_ref_set(trial *T, const float *src) { memcpy(T->ro, src, nwc_ptrial_ref_size(T) * sizeof *src); }
void nwc_ptrial_ref_rerun(trial *T, jprog *p, nt_node *const *rr, const char *ref) { run_rr(T, p, rr, ref, T->Ks, T->ro); }
double nwc_ptrial_lim(const trial *T) { return T->lim; }
void nwc_ptrial_kinds(const trial *T, const int **kinds, nt_node *const **targets) { *kinds = T->kinds, *targets = T->targets; }
double nwc_ptrial_d0(const trial *T, int *ka, int *ks)
{
    if (ka) *ka = T->Ka;
    if (ks) *ks = T->Ks;
    return T->d0;
}
const float *nwc_ptrial_losses(const trial *T, int ref, int *ks)
{
    if (ks) *ks = T->Ks;
    return T->nout && T->len[0] == 1 ? ref ? T->ro : T->co : nullptr;
}

static int pick_bits(void)
{
    const char *e = getenv("NWC_PREC_PICK");
    if (e && *e && strcmp(e, "bits") && strcmp(e, "time")) nwc_fail("NWC_PREC_PICK=%s: bits or time", e);
    return !(e && !strcmp(e, "time"));
}
/* NWC_PREC_GROUPS=8|4 (search): after the candidates, the choice refined by groups of sites - a region of the net (the nearest
   parameter's name, its first three parts up to a numbered one: winding.atlas.decoder, refiners) at one resolution (a site's
   voxels) - each group's sites at fp8 (8) or mx4 (4), every group timed over the choice, then admitted greedily, the most time
   saved first, while the A/B stays within the bound and the step gets 1% faster (the winding model's training: its decoder's
   192^3 level fp8, -6.7% kernel time within bf16's drift; fp8 everywhere drifted 3x). Groups under 2% of the sites' voxels skipped.
   A screen only: a line goes into prectab.inc after the net's real-data accept rule (docs/internals.md, "Accept rules":
   winding training a 33-step loss curve within the baseline's own drift from f32, ultra 500-step block means, inference
   the net's downstream output against f32; the corpus' 48484 rule passed loose screens and lost winding's trajectory) and
   a 5% kernel-time saving */
static int groups_on(void)
{
    const char *e = getenv("NWC_PREC_GROUPS");
    return e && (!strcmp(e, "8") || !strcmp(e, "4")) ? e[0] : 0;
}
static const char *site_op(const site *s, char *buf, size_t n);
static void site_region(const site *s, char *out, size_t n)
{
    char op[256];
    site_op(s, op, sizeof op);
    const char *at = strstr(op, " of ");
    if (!at) at = strstr(op, " near ");
    out[0] = 0;
    if (!at) return;
    const char *m = strchr(at + 1, ' ') + 1;
    size_t k = 0;
    for (int part = 0; part < 3 && *m && *m != ' '; part++) {
        const char *e = m;
        while (*e && *e != '.' && *e != ' ') e++;
        int num = e > m;
        for (const char *c = m; c < e; c++) num &= *c >= '0' && *c <= '9';
        if (num) break;
        if (k + (size_t)(e - m) + 2 >= n) break;
        if (k) out[k++] = '.';
        memcpy(out + k, m, (size_t)(e - m)), k += (size_t)(e - m), out[k] = 0;
        if (*e != '.') break;
        m = e + 1;
    }
}
static void refine_groups(trial *T, const site *S, int ns, const char *head, double lim, char **win, double *best, double *bdev, int vb)
{
    const char f = (char)groups_on();
    int *g = malloc((size_t)ns * sizeof *g), ng = 0;
    char (*reg)[96] = malloc((size_t)ns * sizeof *reg), last[96] = "";
    int64_t *gv = calloc((size_t)ns, sizeof *gv), *gvox = calloc((size_t)ns, sizeof *gvox), tot = 0;
    char *mr = malloc((size_t)ns + 1);
    map_read(S, ns, mr);   /* (read by map-sized reductions: kept f32) */
    for (int i = 0; i < ns; i++) {
        g[i] = -1;
        const int64_t v = site_vox(&S[i]);
        if (!S[i].t || head[i] || mr[i] || !v || lvl((*win)[i]) >= lvl(f)) continue;
        char r[96];
        site_region(&S[i], r, sizeof r);
        if (!r[0]) snprintf(r, sizeof r, "%s", last);   /* (unnamed: the region of the site before it) */
        snprintf(last, sizeof last, "%s", r);
        int j = 0;
        while (j < ng && !(gv[j] == v && !strcmp(reg[j], r))) j++;
        if (j == ng) gv[ng] = v, snprintf(reg[ng], sizeof reg[ng], "%s", r), ng++;
        g[i] = j, gvox[j] += v, tot += v;
    }
    double *tg = malloc((size_t)(ng + 1) * sizeof *tg);
    int *ord = malloc((size_t)(ng + 1) * sizeof *ord), no = 0;
    char *cs = malloc((size_t)ns + 1);
    for (int j = 0; j < ng; j++) {
        tg[j] = 1e30;
        if (gvox[j] * 50 < tot) continue;
        for (int i = 0; i < ns; i++) cs[i] = g[i] == j ? f : (*win)[i];
        cs[ns] = 0;
        jprog *p = build_as(T, cs);
        tg[j] = time_as(T, p, cs);
        nwc_jit_drop(p);
        if (vb) fprintf(stderr, "nwc prec: group %s at %lld voxels (%lld sites' voxels) %c: %.3f ms against %.3f\n", reg[j][0] ? reg[j] : "?", (long long)gv[j], (long long)gvox[j], f, tg[j] * 1e3, *best * 1e3);
        if (tg[j] < 0.99 * *best) ord[no++] = j;
    }
    for (int a = 1; a < no; a++)
        for (int b = a; b > 0 && tg[ord[b]] < tg[ord[b - 1]]; b--) { const int x = ord[b]; ord[b] = ord[b - 1], ord[b - 1] = x; }
    for (int o = 0; o < no; o++) {
        const int j = ord[o];
        for (int i = 0; i < ns; i++) cs[i] = g[i] == j ? f : (*win)[i];
        cs[ns] = 0;
        jprog *p = build_as(T, cs);
        const double t = time_as(T, p, cs), d = t < 0.99 * *best ? nwc_ptrial_dev(T, p, nullptr, cs) : -1;
        nwc_jit_drop(p);
        const int ok = d >= 0 && d <= lim;
        if (vb) fprintf(stderr, "nwc prec: group %s at %lld voxels admitted? %.3f ms, deviation %.2e (bound %.2e): %s\n", reg[j][0] ? reg[j] : "?", (long long)gv[j], t * 1e3, d, lim, ok ? "yes" : d < 0 ? "no (not 1% faster)" : "no (over)");
        if (ok) free(*win), *win = dupas(cs), *best = t, *bdev = d;
    }
    free(g), free(reg), free(gv), free(gvox), free(tg), free(ord), free(cs), free(mr);
}
/* the search's f32 calibration did not fit the device: NWC_PREC=search is auto for the rest of the run (graph.c nwc_prec_auto) */
static int nofit;
int nwc_prec_nofit(void) { return nofit; }
/* (null: the calibration, the largest program it runs, does not fit) */
static char *search(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, site *S, int ns)
{
    const double t0 = now();
    const int vb = verbose();
    trial *T = nwc_ptrial_new(nr, roots, kinds, targets);
    const int Ks = T->Ks;
    const int64_t olen = T->olen;
    char *ref = nwc_prec_ref(S, ns);
    double gb[2] = {0};
    if (!nwc_prec_calibrate(T, nullptr, S, ns, gb)) {
        nofit = 1;
        const int au = nwc_prec_auto();
        fprintf(stderr, "nwc prec: not searched: its f32 program needs %.2f GB at the least, parameters included, and there are %.2f; %s\n", gb[0], gb[1],
                au ? "NWC_PREC=auto for the rest of this run" : "f32, as NWC_GEMM says");
        if (au && !getenv("NWC_GEMM")) setenv("NWC_GEMM", "bf16", 1);   /* (as nt_step_begin does for auto) */
        nwc_ptrial_free(T);
        return free(ref), nullptr;
    }
    char *ref0 = dupas(ref);   /* (the f32 reference) */
    if (!T->train) trained_ref(ref, S, ns);   /* (the calibration's errors against f32 values; the A/B against the training's precision) */
    const int tagged = strcmp(ref, ref0) != 0;
    char *head = malloc((size_t)ns + 1);
    const int nh = mark_heads(nr, roots, kinds, S, ns, head);
    char *cand[NWC_PREC_NC], *candu[NWC_PREC_NC];
    nwc_prec_cands(S, ns, head, cand);
    nwc_prec_cands(S, ns, nullptr, candu);   /* (the heads searched too: each candidate tried with them at its formats first) */
    const double K = envf("NWC_PREC_K", 10);
    /* a reference at a low training precision (an mx4-trained net's mx4 inference): bf16 is itself far from it (0.63 on winding
       fine-tuned at mx4), so K x bf16's deviation admits anything. The bound is K x the reference's own noise instead: its
       deviation when the weights move by a format-sized step (rounded to bf16, as the training A/B's second reference run), at
       least K x the bf16 candidate's deviation from the f32 reference (never looser than an f32-trained net's bound) */
    double dbf = -1;
    if (tagged) {
        jprog *p0 = build_as(T, ref0);
        nwc_ptrial_reference(T, p0, nullptr, ref0);
        nwc_jit_drop(p0);
        if (strcmp(cand[0], ref0)) {
            p0 = build_as(T, cand[0]);
            dbf = nwc_ptrial_dev(T, p0, nullptr, cand[0]);
            nwc_jit_drop(p0);
        }
    }
    jprog *p = build_as(T, ref);
    const double tr = time_as(T, p, ref);
    nwc_ptrial_reference(T, p, nullptr, ref);
    double lim = T->lim;
    if (tagged) {
        const double dn = perturbed_dev(T, p, ref);
        lim = fmax(lim, K * fmax(dn, dbf));
        if (vb) fprintf(stderr, "nwc prec: reference at the training precision (%s): its noise %.2e, bf16 against f32 %.2e, bound %.2e\n", nwc_ckpt_trained(), dn, dbf, lim);
    }
    nwc_jit_drop(p);
    double best = tr, bdev = 0;
    char *win = dupas(ref);
    if (vb) {
        fprintf(stderr, "nwc prec: %d sites (%d at heads, tried quantized first), f32 %.3f ms, deviation from itself %.2e over %d of %d steps, losses", ns, nh, tr * 1e3, T->d0, T->Ka, Ks);
        for (int s = 0; s < Ks && T->nout && T->len[0] == 1; s++) fprintf(stderr, " %.5f", T->ro[s * olen]);
        fprintf(stderr, "\n");
    }
    /* NWC_PREC_PICK=bits (default): the cheapest candidate that passes the A/B, mx4 first (the user's rule: a net is judged at the
       fewest bits within accuracy, whatever today's kernels make of them); time: the fastest passing, a candidate A/B'd only
       when 3% faster than the best so far */
    const int bits = pick_bits();
    static const int ob[NWC_PREC_NC] = {4, 3, 1, 7, 6, 2, 5, 0};
    const char *ae = getenv("NWC_PREC_ALL");   /* (1: every candidate A/B'd, bf16's deviation reported beside the choice) */
    const int all = ae && *ae && strcmp(ae, "0");
    /* the bound anchored to bf16: a candidate may deviate up to NWC_PREC_K (10) x the bf16 candidate's deviation (bf16's own
       deviation measures how far this net's output moves under a rounding at all: the GroupNorm U-Nets' inference moves 2.6e-3
       to 4.5e-3 at bf16, post-norm fp8 6-9x that, fp8 14-15x, the per-tensor error ratio of the formats) */
    double tb = -1, db = -1;   /* (the bf16 candidate's time and deviation, measured first) */
    if (strcmp(cand[0], ref)) {
        p = build_as(T, cand[0]);
        tb = time_as(T, p, cand[0]), db = nwc_ptrial_dev(T, p, nullptr, cand[0]);
        nwc_jit_drop(p);
        if (K > 0 && db >= 0 && !tagged) lim = fmax(lim, K * db);
    }
    int won = 0;
    /* every site eligible: each candidate first with the heads at its formats (candu), then with them kept f32 / bf16 (cand,
       mark_heads); bits takes the first passing, so a head is quantized wherever that passes */
    const char *tried[2 * NWC_PREC_NC];
    for (int ei = 0; ei < 2 * NWC_PREC_NC && !(bits && won && !all); ei++) {
        const int ci = ei / 2, c = bits ? ob[ci] : ci;
        const char *cs = ei & 1 ? cand[c] : candu[c];
        tried[ei] = cs;
        int dup = !strcmp(cs, ref);
        for (int dj = 0; dj < ei; dj++) dup |= !strcmp(cs, tried[dj]);
        if (dup) continue;
        double t, d = -1;
        if (cs == cand[0] && tb >= 0) t = tb, d = bits || all || t < 0.97 * best ? db : -1;
        else {
            p = build_as(T, cs);
            t = time_as(T, p, cs);
            if (bits || all || t < 0.97 * best) d = nwc_ptrial_dev(T, p, nullptr, cs);
            nwc_jit_drop(p);
        }
        /* (bits: the post-norm candidates store bf16 as the bf16 candidate does, and stage fp8 / mx4 too: taken over it only when 3% faster) */
        const int ok = d >= 0 && d <= lim && !(bits && (c == 5 || c == 6) && tb >= 0 && !(t < 0.97 * tb));
        if (ok && (bits ? !won : t < 0.97 * best)) best = t, bdev = d, free(win), win = dupas(cs), won = 1;
        if (vb) {
            if (d < 0) fprintf(stderr, "nwc prec: candidate %d%s %s %.3f ms, not 3%% faster", c, ei & 1 ? "" : "h", cs, t * 1e3);
            else fprintf(stderr, "nwc prec: candidate %d%s %s %.3f ms, deviation %.2e%s:", c, ei & 1 ? "" : "h", cs, t * 1e3, d, d <= lim ? ok ? "" : " (not 3% faster than bf16)" : " (over)");
            for (int s = 0; d >= 0 && s < Ks && T->nout && T->len[0] == 1; s++) fprintf(stderr, " %.5f", T->co[s * olen]);
            fprintf(stderr, "\n");
        }
    }
    /* never slower than the bf16 baseline (no site stored low, the weights bf16 operands: NWC_GEMM=bf16 alone, what auto runs
       besides its sites): the choice and the baseline timed alternately, NWC_PREC_CONFIRM (3) rounds each, best of each; the
       choice kept only when NWC_PREC_MARGIN (3%) faster, else the baseline (a tie, or within noise). The search's other times are
       one program each, in turn: ift3's inference chose bf16 storage with e4m3 weights at 8.77 ms against the f32 storage's
       8.43 (bits: the cheapest passing, unchecked against time), the benchmark 13.6 against 11.5 ms (NWC_PREC=f32) */
    if (groups_on()) refine_groups(T, S, ns, head, lim, &win, &best, &bdev, vb);
    char *base = malloc((size_t)ns + 1);
    for (int i = 0; i < ns; i++) base[i] = S[i].kind == S_W ? 'b' : 'f';
    base[ns] = 0;
    const int R = (int)envf("NWC_PREC_CONFIRM", 3);   /* (0: no confirmation) */
    if (R > 0 && strcmp(win, base)) {
        const double mg = envf("NWC_PREC_MARGIN", 0.03);
        double tw = 1e30, tz = 1e30;
        for (int r = 0; r < 2 * R; r++) {
            const int w = (r & 1) ^ (r >> 1 & 1);   /* (base, win, win, base, ...: neither always first) */
            const char *as = w ? win : base;
            p = build_as(T, as);
            const double t = time_as(T, p, as);
            nwc_jit_drop(p);
            if (w) tw = fmin(tw, t);
            else tz = fmin(tz, t);
        }
        const int keep = tw < (1 - mg) * tz;
        if (vb) fprintf(stderr, "nwc prec: the choice %.3f ms against the bf16 baseline %.3f ms (best of %d, alternating): %s\n", tw * 1e3, tz * 1e3, R,
                        keep ? "kept" : "the baseline");
        if (!keep) free(win), win = dupas(base), best = tz, bdev = -1;
    }
    free(base);
    if (vb) {
        for (int i = 0; i < ns; i++) {
            char sh[64];
            fprintf(stderr, "nwc prec: site %d %-6s %-16s err bf16 %.4f fp8 %.4f mx4 %.4f -> %c%s est fp8 %.4f %.4f %.4f %.4f mx4 %.4f %.4f %.4f %.4f\n", i + 1, skn[S[i].kind],
                    nwc_shape_str(S[i].kind == S_W ? S[i].t->in[1] : S[i].t, sh, sizeof sh), S[i].err[1], S[i].err[2], S[i].err[3], win[i], head[i] ? " (head)" : "",
                    S[i].alt[0], S[i].alt[1], S[i].alt[2], S[i].alt[3], S[i].alt[4], S[i].alt[5], S[i].alt[6], S[i].alt[7]);
        }
        int cnt[5][4] = {{0}};
        for (int i = 0; i < ns; i++) cnt[S[i].kind][lvl(win[i])]++;
        fprintf(stderr, "nwc prec: chose");
        for (int k = 0; k < 5; k++) fprintf(stderr, " %s f%d/b%d/8:%d/4:%d", skn[k], cnt[k][0], cnt[k][1], cnt[k][2], cnt[k][3]);
        fprintf(stderr, "; %.3f -> %.3f ms (x%.2f), deviation %.2e, search %.1f s\n", tr * 1e3, best * 1e3, tr / best, bdev, now() - t0);
    }
    for (int c = 0; c < NWC_PREC_NC; c++) free(cand[c]), free(candu[c]);
    free(ref), free(ref0), free(head);
    nwc_ptrial_free(T);
    return win;
}

/* ---- per graph key ---- */
static struct { uint64_t h; char *as; } memo[64];
static int nmemo, nsearch;
static char last[4096];
void nwc_prec_reset(void)
{
    for (int i = 0; i < nmemo; i++) free(memo[i].as);
    nmemo = 0, nofit = 0;
}
/* the step's graph, cheaply (the memo's key: the graph key costs as much again as the program cache's lookup, ~1.5 ms on
   ultra): every node's op, type, shape, attributes and inputs (by distance back, parameters by id), the roots, the knobs */
static uint64_t fingerprint(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, const char *knobs)
{
    size_t n;
    nt_node *const *v = nwc_step_nodes(&n);
    uint64_t h = fnv(knobs) ^ (uint64_t)nwc_backend() << 56, c;
#define MIX(x) (h = (h ^ (uint64_t)(x)) * 0x100000001b3ull)
    for (size_t i = 0; i < n; i++) {
        const nt_node *t = v[i];
        MIX(t->op | t->dt << 8 | t->rank << 16 | t->nin << 24);
        for (int d = 0; d < t->rank; d++) MIX(t->shape[d]);
        for (int d = 0; d < NT_MAXDIM; d++)
            if (t->a[d] | t->b[d]) MIX(d), MIX(t->a[d]), MIX(t->b[d]);
        for (int k = 0; k < t->nin; k++) MIX(t->in[k]->op == OP_PARAM ? t->in[k]->id : t->id - t->in[k]->id);
        memcpy(&c, &t->c, 8), MIX(c);
        if (t->op >= OP_CONV)
            for (int d = 0; d < 11; d++) MIX(t->cv[d]);
    }
    const uint64_t top = n ? v[n - 1]->id : 0;
    for (int r = 0; r < nr; r++) MIX(roots[r]->op == OP_PARAM ? roots[r]->id : top - roots[r]->id), MIX(kinds[r]), MIX(targets && targets[r] ? targets[r]->id : 0);
#undef MIX
    return h;
}
uint64_t nwc_prec_fingerprint(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, const char *knobs)
{
    return fingerprint(nr, roots, kinds, targets, knobs);
}
const char *nwc_prec_last(int *searches)
{
    if (searches) *searches = nsearch;
    return last;
}

/* ---- NWC_PREC=auto (the default on the GPU, graph.c nwc_prec_auto): no search. A net calibrated once (NWC_PREC=search over
   examples/nets, scripts/preccal.sh) is in the table (prectab.inc, NWC_PREC_TABLE=file before it), keyed by its graph's
   signature: its structure, not its sizes, so one entry serves every patch and batch. Another graph takes the rules derived from
   that corpus (rules()). ---- */
static uint64_t signature(int nr, nt_node *const *roots, const int *kinds)
{
    size_t n;
    nt_node *const *v = nwc_step_nodes(&n);
    uint64_t h = 1469598103934665603ull;
#define MIX(x) (h = (h ^ (uint64_t)(x)) * 0x100000001b3ull)
    for (size_t i = 0; i < n; i++) {
        const nt_node *t = v[i];
        MIX(t->op | t->dt << 8 | t->rank << 16 | t->nin << 24);
        for (int k = 0; k < t->nin; k++) {
            const nt_node *u = t->in[k];
            if (u->op == OP_PARAM) {   /* (a parameter's shape is the architecture's) */
                MIX(1ull << 40 | (uint64_t)u->rank);
                for (int d = 0; d < u->rank; d++) MIX(u->shape[d]);
            } else MIX(t->id - u->id);
        }
        if (t->op >= OP_CONV)
            for (int d = 0; d < 11; d++) MIX(t->cv[d]);
    }
    const uint64_t top = n ? v[n - 1]->id : 0;
    for (int r = 0; r < nr; r++) MIX(kinds[r]), MIX(roots[r]->op == OP_PARAM ? 0 : top - roots[r]->id);
#undef MIX
    return h;
}
/* the sites' signature: each site's kind, its node's op and rank, a weight's shape (a conv's, an attention's head dims), in site
   order, and the roots' kinds - not the graph between them (a change elsewhere in the graph - attention v3's backward
   inputs - re-keyed the winding model's graph signature, and auto fell to the rules), nor the GEMM sites (nwc_gemm_mx_ok:
   on or off, one key; a line read over the other sites, the GEMMs bf16) */
static uint64_t site_sig(int nr, const int *kinds, const site *S, int ns)
{
    uint64_t h = 0x9e3779b97f4a7c15ull;
#define MIX(x) (h = (h ^ (uint64_t)(x)) * 0x100000001b3ull)
    for (int i = 0; i < ns; i++) {
        const nt_node *t = S[i].t;
        if (t && t->op == OP_MATMUL) continue;
        MIX(S[i].kind);
        if (!t) { MIX(0xff); continue; }
        MIX(t->op | t->rank << 8);
        if (S[i].kind == S_W && t->nin > 1)
            for (int d = 0; d < t->in[1]->rank; d++) MIX(t->op == OP_CONV ? t->in[1]->shape[d] : t->in[1]->shape[d] * (d >= t->in[1]->rank - 1));
    }
    int tr = 0;
    for (int r = 0; r < nr; r++) tr |= kinds[r] == 1;
    MIX(tr);
#undef MIX
    return h;
}
static uint64_t last_sig, last_ssig;
uint64_t nwc_prec_last_ssig(void) { return last_ssig; }
uint64_t nwc_prec_last_sig(void) { return last_sig; }
static const char *const prectab[] = {
#include "prectab.inc"
    nullptr};
/* a table line "name mode signature sites choice [@device]": the choice when the signature and the site count match, and the
   device (nwc_dev_key: the GPU's name and SMs) when the line names one (malloc'd; *exact 1 then). A format's speed is the
   device's: ift3's inference at bf16 storage and e4m3 weights ran 9% faster than bf16 alone on an RTX 5060 Ti, 18% slower on
   an RTX PRO 4500; a line of this device first, else one naming none */
static char *tab_line(const char *l, uint64_t sig, uint64_t ssig, int ns, char *who, size_t nw, int *exact)
{
    char nm[64], md[16];
    unsigned long long sg, dv;
    int k, off = 0;
    if (sscanf(l, "%63s %15s %llx %d %n", nm, md, &sg, &k, &off) != 4 || !off || (sg != sig && sg != ssig) || k != ns) return nullptr;
    const char *a = l + off;
    if ((int)strspn(a, "fb84xyefgnmv") < ns) return nullptr;
    const char *d = strchr(a + ns, '@');
    *exact = 0;
    if (d) {
        if (sscanf(d + 1, "%llx", &dv) != 1 || nwc_backend() != BK_GPU || dv != nwc_dev_key()) return nullptr;
        *exact = 1;
    }
    snprintf(who, nw, "%s %s%s", nm, md, d ? " (this device)" : "");
    char *as = malloc((size_t)ns + 1);
    memcpy(as, a, (size_t)ns), as[ns] = 0;
    return as;
}
/* nt_prec_net: the net's name; the modes auto ran (1 train, 2 infer) and those a line of its name matched */
static char net_name[64];
static int net_ran, net_hit;
static int line_names(const char *l, const char *nm, const char *md)
{
    char n[64], m[16];
    if (sscanf(l, "%63s %15s", n, m) != 2 || strcmp(n, nm) || strcmp(m, md)) return 0;
    const char *d = strchr(l, '@');
    unsigned long long dv;
    return !d || (sscanf(d + 1, "%llx", &dv) == 1 && nwc_backend() == BK_GPU && dv == nwc_dev_key());
}
static int table_names(const char *md)
{
    for (int i = 0; prectab[i]; i++)
        if (line_names(prectab[i], net_name, md)) return 1;
    return 0;
}
/* a graph of a net that has calibrated lines for its mode, matching none of them: a graph change (a new op, a fused or split site)
   re-keys it, and auto silently falls back to the unchecked rules (winding --discover's decoder ran on them, one site more than its
   line). Loud, once a graph, naming the nearest line (the closest site count); NWC_PREC_STRICT=1 fails the run at exit */
static int unmatched;
static void unmatched_graph(int nr, const int *kinds, uint64_t sig, uint64_t ssig, int ns)
{
    int train = 0;
    for (int r = 0; r < nr; r++) train |= kinds[r] == 1;
    const char *md = train ? "train" : "infer";
    if (!*net_name || !table_names(md)) return;
    static uint64_t said[64];
    static int nsaid;
    for (int i = 0; i < nsaid; i++)
        if (said[i] == ssig) return;
    if (nsaid < 64) said[nsaid++] = ssig;
    unmatched = 1;
    const char *near = nullptr;
    int nd = 1 << 30, nc = 0;
    for (int i = 0; prectab[i]; i++) {
        char n[64], m[16];
        unsigned long long k;
        int c;
        if (sscanf(prectab[i], "%63s %15s %llx %d", n, m, &k, &c) == 4 && !strcmp(n, net_name) && !strcmp(m, md) && abs(c - ns) < nd) nd = abs(c - ns), nc = c, near = prectab[i];
    }
    char nk[64] = "";
    if (near) sscanf(near, "%*s %*s %63s", nk);
    fprintf(stderr, "nwc prec: WARNING: %s %s: this graph (signature %016llx, sites %016llx, %d sites) matches none of the net's calibrated table "
                    "lines (nearest: %s, %d sites): it runs on the unchecked rules. Re-key or recalibrate its line (NWC_PREC_SITES dumps its sites)\n",
            net_name, md, (unsigned long long)sig, (unsigned long long)ssig, ns, nk, nc);
    nwc_remark("prec", 1, nullptr, -1, nullptr, "prec-graph-unmatched", -1, "re-key the net's table line by this graph's site signature, or calibrate it",
               "%s %s: graph %016llx (%d sites) matches none of the net's table lines", net_name, md, (unsigned long long)ssig, ns);
}
static void net_check(void)
{
    if (getenv("NWC_PREC_TABLE")) return;   /* (a test's own table) */
    static const char *const md[2] = {"train", "infer"};
    int bad = 0;
    for (int m = 0; m < 2; m++)
        if (net_ran & (1 << m) && !(net_hit & (1 << m)) && table_names(md[m])) {
            fprintf(stderr, "nwc prec: %s %s: its table line matched no graph of this run (orphaned by a graph change: re-key it by the site "
                            "signature, or calibrate it again)\n", net_name, md[m]);
            nwc_remark("prec", 1, nullptr, -1, nullptr, "prec-table-orphan", -1, "re-key the line (NWC_PREC_VERBOSE prints the site signature) or NWC_PREC=search",
                       "%s %s: a table line names this net, none matched its graph", net_name, md[m]);
            bad = 1;
        }
    const char *st = getenv("NWC_PREC_STRICT");
    if ((bad || unmatched) && st && strcmp(st, "0")) {   /* (the gate's smoke greps "nwc:": say why it exits 3) */
        fprintf(stderr, "nwc: NWC_PREC_STRICT: exit 3, %s precision table line (src/prectab.inc): re-key it by the site signature "
                        "printed above (nwc prec: WARNING / orphaned)\n", bad ? "an orphaned" : "a graph matching no");
        fflush(stderr), _exit(3);
    }
}
static const char *set_over;   /* (nt_prec_file) */
void nt_prec_file(const char *path) { set_over = path; }
void nt_prec_net(const char *name)
{
    if (!*net_name) atexit(net_check);
    snprintf(net_name, sizeof net_name, "%s", name ? name : "");
}
static char *tab_find(uint64_t sig, uint64_t ssig, int ns, char *who, size_t nw)
{
    char *best = nullptr, w[96];
    int bx = -1, x;
    /* (the file's lines before the shipped table's; a line of this device over one naming none, else the first) */
    const char *fn = getenv("NWC_PREC_TABLE");
    if ((set_over && !*set_over) || (fn && !strcmp(fn, "none"))) return nullptr;   /* (no table: the rules) */
    FILE *f = fn && *fn ? fopen(fn, "r") : nullptr;
    char *line = nullptr;
    size_t cap = 0;
    while (f && bx < 1 && getline(&line, &cap, f) > 0) {
        char *as = line[0] != '#' ? tab_line(line, sig, ssig, ns, w, sizeof w, &x) : nullptr;
        if (as && x > bx) free(best), best = as, bx = x, snprintf(who, nw, "%s", w);
        else free(as);
    }
    if (f) fclose(f);
    free(line);
    for (int i = 0; bx < 1 && prectab[i]; i++) {
        char *as = tab_line(prectab[i], sig, ssig, ns, w, sizeof w, &x);
        if (as && x > bx) free(best), best = as, bx = x, snprintf(who, nw, "%s", w);
        else free(as);
    }
    return best;
}
/* the rules, from the calibrated corpus (docs/internals.md, "Precision by default"; 2026-12, 30 nets, RTX PRO 4500): a training
   step stores activations (and the staged ones) and runs the weights in mx4 (every trained net passed its A/B at mx4 activations),
   the gradients in fp8 (dino_train's failed at mx4); an inference step keeps f32 sites on the bf16 mma (fp8 moved the GroupNorm
   U-Nets' random-init outputs 17-22%, bf16 storage 1.5-1.8%, over the A/B's 1%). The heads (mark_heads) f32, bf16-mma weights */
static char *rules(int nr, nt_node *const *roots, const int *kinds, const site *S, int ns)
{
    int train = 0;
    for (int r = 0; r < nr; r++) train |= kinds[r] == 1;
    static const char kt[5] = {'4', '8', '4', '8', '4'}, ki[5] = {'f', 'f', 'f', 'f', '8'};   /* act, grad, staged act, staged grad, weight */
    char *head = malloc((size_t)ns + 1), *as = malloc((size_t)ns + 1);
    mark_heads(nr, roots, kinds, S, ns, head);
    for (int i = 0; i < ns; i++) as[i] = !S[i].t ? 'f' : head[i] ? (S[i].kind == S_W ? 'b' : 'f') : (train ? kt : ki)[S[i].kind];
    for (int i = 0; i < ns; i++)
        if (S[i].t && (S[i].t->op == OP_ATTN || S[i].t->op == OP_MATMUL)) as[i] = 'b';   /* (rules are unchecked: the attention bf16 until a search or the table says) */
    /* a training step: the bf16 baseline (stored f32, bf16 weights) - only a table line or a search, both checked against f32,
       choose MX / fp8 for training. The corpus' mx4 training rule, unchecked on a net outside it, moved the winding surface
       model's step-0 loss 26% from f32 / PyTorch (2.025 against 1.602; bf16 1.8e-3) and its gradients 30-140%, and lost the
       33-step trajectory (1.11 against 0.85); on conv nets its step-0 gradients move ~8% */
    if (train)
        for (int i = 0; i < ns; i++) as[i] = S[i].kind == S_W ? 'b' : 'f';
    as[ns] = 0;
    free(head);
    return as;
}
static void knobs_of(char *knobs, size_t n)
{
    snprintf(knobs, n, ";prec7 k%g %c%g %g %g %d r%d %s %s %s", envf("NWC_PREC_K", 10), pick_bits() ? 'b' : 't', envf("NWC_PREC_PERTURB", 1), envf("NWC_PREC_BUDGET", 0.2), envf("NWC_PREC_TOL", 0.01), (int)envf("NWC_PREC_STEPS", 8),
             (int)envf("NWC_PREC_REPEAT", 2), getenv("NWC_ACT_SR") ? getenv("NWC_ACT_SR") : "", getenv("NWC_GEMM") ? getenv("NWC_GEMM") : "",
             getenv("NWC_PREC_PROTECT") ? getenv("NWC_PREC_PROTECT") : "");
    if (strcmp(nwc_ckpt_trained(), "f32")) snprintf(knobs + strlen(knobs), n - strlen(knobs), " t%s", nwc_ckpt_trained());
    if (groups_on()) snprintf(knobs + strlen(knobs), n - strlen(knobs), " g%c", groups_on());
}
/* auto's choice; a table entry also seeds the search's cache (NWC_PREC=search then takes the calibrated choice) */
static char *auto_choice(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, const site *S, int ns)
{
    const uint64_t sig = last_sig = signature(nr, roots, kinds), ssig = last_ssig = site_sig(nr, kinds, S, ns);
    char who[96] = "rules";
    char *as = tab_find(sig, ssig, ns, who, sizeof who);
    if (!as) {   /* (a line from before the GEMMs were sites, nwc_gemm_mx_ok: its choice for the other sites, the GEMMs bf16) */
        int ng = 0;
        for (int i = 0; i < ns; i++) ng += !(S[i].t && S[i].t->op == OP_MATMUL);
        char *a0 = ng < ns ? tab_find(sig, ssig, ng, who, sizeof who) : nullptr;
        if (a0) {
            as = malloc((size_t)ns + 1);
            for (int i = 0, j = 0; i < ns; i++) as[i] = S[i].t && S[i].t->op == OP_MATMUL ? 'b' : a0[j++];
            as[ns] = 0, free(a0);
        }
    }
    if (as && nt_devices() <= 1) {
        char knobs[160];
        knobs_of(knobs, sizeof knobs);
        char *key = nwc_graph_key(nr, roots, kinds, targets, nwc_backend());
        key = realloc(key, strlen(key) + strlen(knobs) + 1), strcat(key, knobs);
        char *path = nwc_prec_path(key), tp[1400];
        FILE *f = fopen(path, "r");
        if (f) fclose(f);
        else if ((f = nwc_cache_wopen(path, tp, sizeof tp))) fprintf(f, "%s\n", as), nwc_cache_wclose(f, tp, path);
        free(path), free(key);
    }
    {
        int tr = 0;
        for (int r = 0; r < nr; r++) tr |= kinds[r] == 1;
        net_ran |= tr ? 1 : 2;
        char n[64], m[16];
        if (as && sscanf(who, "%63s %15s", n, m) == 2 && !strcmp(n, net_name)) net_hit |= !strcmp(m, "train") ? 1 : 2;
    }
    if (!as) unmatched_graph(nr, kinds, sig, ssig, ns);
    if (!as) {
        as = rules(nr, roots, kinds, S, ns);
        /* (loud, once a signature: a net the table should know that misses its line runs unchecked rules) */
        static uint64_t said[64];
        static int nsaid;
        int seen = 0;
        for (int i = 0; i < nsaid; i++) seen |= said[i] == ssig;
        if (!seen) {
            if (nsaid < 64) said[nsaid++] = ssig;
            int train = 0;
            for (int r = 0; r < nr; r++) train |= kinds[r] == 1;
            fprintf(stderr, "nwc prec: auto: no table line for this %s graph (signature %016llx, sites %016llx, %d sites): the rules (%s)\n",
                    train ? "training" : "inference", (unsigned long long)sig, (unsigned long long)ssig, ns, train ? "the bf16 baseline" : "checked formats");
            nwc_remark("prec", 1, nullptr, -1, nullptr, "prec-rules-fallback", -1, "NWC_PREC=search on this net, and its line in src/prectab.inc",
                       "auto found no table line for signature %016llx / sites %016llx (%d sites, %s): unchecked rules", (unsigned long long)sig,
                       (unsigned long long)ssig, ns, train ? "training: the bf16 baseline" : "inference");
            /* (NWC_CONV_FP8 on the bf16 baseline does nothing: it only adds sites, and the rules keep them bf16) */
            if (train && !getenv("NWC_PREC_SET") && nwc_conv_fp8())
                fprintf(stderr, "nwc prec: WARNING: NWC_CONV_FP8=1 is set, but this training graph has no table line and runs the bf16 baseline: "
                        "the flag changes NO kernel. Give the formats with NWC_PREC_SET=<file> (NWC_PREC_SITES lists the sites), or add the net's "
                        "line to src/prectab.inc\n");
        }
    }
    if (verbose()) {
        int cnt[5][4] = {{0}};
        for (int i = 0; i < ns; i++) cnt[S[i].kind][lvl(as[i])]++;
        fprintf(stderr, "nwc prec: auto (%s), signature %016llx, sites %016llx, %d sites:", who, (unsigned long long)sig, (unsigned long long)ssig, ns);
        for (int k = 0; k < 5; k++) fprintf(stderr, " %s f%d/b%d/8:%d/4:%d", skn[k], cnt[k][0], cnt[k][1], cnt[k][2], cnt[k][3]);
        fprintf(stderr, "\n");
    }
    return as;
}

/* (k:abcde: a format a site kind, S_ACT S_GRAD S_SACT S_SGRAD S_W: k:bb8f8 post-norm fp8, stored bf16 and the staged norm +
   activation and the weights e4m3; k:ff8f8 stores f32, 4 bytes a value) */
static char *forced(int ns, const site *S)
{
    const char *f = getenv("NWC_PREC_FORCE");
    char *as = malloc((size_t)ns + 1);
    const size_t m = strlen(f);
    if (!strncmp(f, "k:", 2) && m == 7) {
        for (int i = 0; i < ns; i++) as[i] = f[2 + S[i].kind];
        as[ns] = 0;
        return as;
    }
    for (int i = 0; i < ns; i++) as[i] = f[(size_t)i % m];
    as[ns] = 0;
    return as;
}

/* a site's net op: its conv / GEMM / attention, a stored tensor's producer (perflint.c nwc_lint_op: the nearest parameter's name) */
static const char *site_op(const site *s, char *buf, size_t n)
{
    const nt_node *t = s->t;
    if (t && t->op == OP_QUANT && t->nin) t = t->in[0];
    return nwc_lint_op(t, buf, n);
}
/* a site's name, stable across knobs and graph edits elsewhere: its kind, op, shape, the nearest named parameter upstream (where
   in the net: the layer), a GEMM's pass; "@k" the k-th of a name (k > 1). No spaces (NWC_PREC_SITES' key=, a set's "@name") */
static void site_name(const site *st, char *buf, size_t n)
{
    const nt_node *t = st->t, *b = t && t->op == OP_QUANT && t->nin ? t->in[0] : t;
    if (!b) {
        snprintf(buf, n, "%s:-", skn[st->kind]);
        return;
    }
    const nt_node *q[512], *w = nullptr;   /* (breadth first through the inputs: the nearest parameter) */
    pset seen = {0};
    int h = 0, e = 0;
    /* (a conv's or GEMM's own weight first: its input's layer is the one before) */
    if ((b->op == OP_CONV || b->op == OP_MATMUL) && b->nin > 1) q[e++] = b->in[1], pset_add(&seen, b->in[1]);
    q[e++] = b, pset_add(&seen, b);
    while (h < e && !w) {
        const nt_node *x = q[h++];
        if (x->op == OP_PARAM && x->name && *x->name) w = x;
        for (int i = 0; i < x->nin && e < 512; i++)
            if (pset_add(&seen, x->in[i])) q[e++] = x->in[i];
    }
    free(seen.k);
    char sh[96];
    nwc_shape_str(b, sh, sizeof sh);
    const char *role = "";
    if (t->op == OP_MATMUL) {
        int64_t par;
        const int ro = nwc_mm_role(t->a[4], &par);
        role = ro == 1 ? ":dgrad" : ro == 2 ? ":wgrad" : ":fwd";
    }
    snprintf(buf, n, "%s:%s:%s:%s%s", skn[st->kind], nwc_op_name[b->op], sh, w ? w->name : "-", role);
    for (char *c = buf; *c; c++)
        if (*c == ' ') *c = '_';
}
static char **site_names(const site *S, int ns)
{
    char **nm = calloc((size_t)ns + 1, sizeof *nm);
    for (int i = 0; i < ns; i++) {
        char b[300];
        site_name(&S[i], b, sizeof b);
        int k = 1;
        for (int j = 0; j < i; j++) k += !strcmp(nm[j], b) || (!strncmp(nm[j], b, strlen(b)) && nm[j][strlen(b)] == '@');
        if (k > 1) {
            const size_t l = strlen(b);
            snprintf(b + l, sizeof b - l, "@%d", k);
        }
        nm[i] = strdup(b);
    }
    return nm;
}
/* the index signature of a graph's first n sites: their kinds, ops, ranks and shapes in order, GEMMs too ("#i" set lines need it) */
static uint64_t index_sig(const site *S, int n)
{
    uint64_t h = 0x84222325cbf29ce4ull;
    for (int i = 0; i < n; i++) {
        const nt_node *t = S[i].t;
        h = (h ^ (uint64_t)S[i].kind) * 0x100000001b3ull;
        h = (h ^ (uint64_t)(t ? t->op | t->rank << 8 : 0xffff)) * 0x100000001b3ull;
        for (int d = 0; t && d < t->rank; d++) h = (h ^ (uint64_t)t->shape[d]) * 0x100000001b3ull;
    }
    return h;
}
/* NWC_PREC_SET=<file> (an A/B, any mode): over the choice (auto's, the search's), lines "<text> <5 of f b 8 4 .>": the sites whose
   net op (NWC_PREC_SITES) contains text ('*' every site; "@name" the site of that name, NWC_PREC_SITES' key=; "~text" the sites whose name contains text, "~act:conv:"
   every conv output's; "#i-j" the sites
   i..j, only under a line "index N <hex>" equal to this graph's first N sites' signature, the dump's header) take the kinds'
   formats (act, grad, staged act, staged grad, weight; '.' keeps), later lines over earlier; the heads (mark_heads) kept. Text
   after "train:" or "infer:": that line in training (inference) graphs alone - a distillation's student apart from its teachers
   (mega2 S1: "train:* 88484", e2m1 weights on the student, the teachers' inference graphs untouched). In
   the run's first graph a line that names no site fails the run ('?' before it: optional): a set made from another graph's
   dump must not land elsewhere (a7da's job 535: "#i" lines from a dump without NWC_CONV_FP8, run with it, set conv
   activations and weights to e2m1). NWC_PREC_SITES=<file>: the sites, a line each (index, kind, format, voxels, net op, key=
   name) - a per-site search's input */
static int set_graphs;   /* (graphs site_set has read a set for: the first is strict) */
/* (the set's next line: a file's, or, for nt_prec_file("=..."), of the text after the '=', whose lines end at ';' or '\n') */
static int set_line(FILE *f, const char **t, char **line, size_t *cap)
{
    if (f) return getline(line, cap, f) > 0;
    if (!*t || !**t) return 0;
    const size_t n = strcspn(*t, ";\n");
    if (*cap < n + 2) *line = realloc(*line, *cap = n + 2);
    while (**t == ' ') ++*t;
    const size_t m = strcspn(*t, ";\n");
    memcpy(*line, *t, m), (*line)[m] = '\n', (*line)[m + 1] = 0;
    *t += m + ((*t)[m] != 0);
    return 1;
}
static char *site_set(int nr, nt_node *const *roots, const int *kinds, const site *S, int ns, const char *as)
{
    const char *fs = set_over ? set_over : getenv("NWC_PREC_SET"), *fd = getenv("NWC_PREC_SITES");
    if (!(fs && *fs) && !(fd && *fd)) return nullptr;
    char *o = dupas(as), *head = malloc((size_t)ns + 1), op[256];
    mark_heads(nr, roots, kinds, S, ns, head);
    const char *tx = fs && *fs == '=' ? fs + 1 : nullptr;
    FILE *f = fs && *fs && !tx ? fopen(fs, "r") : nullptr;
    if (fs && *fs && !f && !tx) nwc_fail("NWC_PREC_SET: cannot read %s", fs);
    char *line = nullptr, pat[300], fm[8];
    size_t cap = 0;
    int nset = 0, idx_ok = -1, nskip = 0;   /* (idx_ok: -1 no "index" line, 0 not this graph's, 1 this graph's) */
    char **nm = f || tx ? site_names(S, ns) : nullptr;
    const int strict = (f || tx) && set_graphs++ == 0;
    int gtrain = 0;   /* (a "train:" / "infer:" line: that mode's graphs alone) */
    for (int r = 0; r < nr; r++) gtrain |= kinds[r] == 1;
    while (set_line(f, &tx, &line, &cap)) {
        if (line[0] == '\n' || (line[0] == '#' && line[1] != '#' && !(line[1] >= '0' && line[1] <= '9'))) continue;
        int in;
        unsigned long long ih;
        if (sscanf(line, "index %d %llx", &in, &ih) == 2) {
            idx_ok = in >= 0 && in <= ns && index_sig(S, in) == (uint64_t)ih;
            if (!idx_ok && strict)
                nwc_fail("NWC_PREC_SET %s: \"index %d %016llx\" is not this graph's (%d sites, its first %d: %016llx): its \"#i\" lines would name other sites", fs,
                         in, ih, ns, in <= ns ? in : ns, (unsigned long long)index_sig(S, in <= ns && in >= 0 ? in : ns));
            continue;
        }
        if (sscanf(line, "%299s %7s", pat, fm) != 2 || strlen(fm) != 5 || strspn(fm, "fb84xyefgnmv.") != 5) nwc_fail("NWC_PREC_SET: bad line: %s", line);
        const int mtr = !strncmp(pat, "train:", 6), min = !strncmp(pat, "infer:", 6);
        if ((mtr && !gtrain) || (min && gtrain)) {
            nskip++;
            continue;
        }
        const int opt = pat[6 * (mtr || min)] == '?';
        const char *pt = pat + 6 * (mtr || min) + opt;
        int lo = -1, hi = -1;
        if (pt[0] == '#' && sscanf(pt + 1, "%d-%d", &lo, &hi) < 1) nwc_fail("NWC_PREC_SET: bad range: %s", pt);
        if (lo >= 0 && hi < 0) hi = lo;
        if (lo >= 0 && idx_ok != 1) {   /* (an index means a site only in the graph its dump was made from) */
            if (strict && !opt)
                nwc_fail("NWC_PREC_SET %s: \"%s\": site indices need the dump's \"index N <hex>\" line before them, equal to this graph's; name sites "
                         "with \"@name\" (NWC_PREC_SITES' key=)", fs, pt);
            nskip++;
            continue;
        }
        int nhit = 0, ghit = 0;
        for (int i = 0; i < ns; i++) {
            if (!S[i].t) continue;
            const int hit = lo >= 0 ? i >= lo && i <= hi : pt[0] == '@' ? !strcmp(nm[i], pt + 1) : pt[0] == '~' ? strstr(nm[i], pt + 1) != nullptr : !strcmp(pt, "*") || strstr(site_op(&S[i], op, sizeof op), pt);
            nhit += hit, ghit += hit && S[i].t->op == OP_MATMUL;
            if (!hit || head[i] || fm[S[i].kind] == '.') continue;
            if (strchr("xyegnmv", fm[S[i].kind]) && S[i].t->op != OP_MATMUL) continue;   /* (the mixed choices a GEMM's alone; f elsewhere is f32) */
            o[i] = fm[S[i].kind], nset++;
        }
        if (nhit && !ghit && strict && !opt && strpbrk(fm, "xyegnmv"))   /* (a letter no site it names takes: not silently dropped) */
            nwc_fail("NWC_PREC_SET %s: \"%s %s\": x y e g n m v are a GEMM site's formats, and the line names no GEMM site", fs, pt, fm);
        if (!nhit && strict && !opt) nwc_fail("NWC_PREC_SET %s: \"%s\" names no site of this graph (%d sites; NWC_PREC_SITES lists them)", fs, pt, ns);
        if (!nhit) nskip++;
    }
    if (f) fclose(f);
    free(line);
    if (fs && *fs) fprintf(stderr, "nwc prec: NWC_PREC_SET %s: %d site formats set%s%.0d%s\n", *fs == '=' ? "(the program's)" : fs, nset, nskip ? ", lines naming no site here: " : "", nskip, "");
    static int dumped;   /* (every graph of the run, each under its header: a run of several graphs, winding --discover's encoder and decoder) */
    FILE *d = fd && *fd ? fopen(fd, dumped++ ? "a" : "w") : nullptr;
    if (d) {
        int train = 0;
        for (int r = 0; r < nr; r++) train |= kinds[r] == 1;
        fprintf(d, "# %s %s graph, signature %016llx, sites %016llx, %d sites\nindex %d %016llx\n", *net_name ? net_name : "-", train ? "train" : "infer",
                (unsigned long long)signature(nr, roots, kinds), (unsigned long long)site_sig(nr, kinds, S, ns), ns, ns, (unsigned long long)index_sig(S, ns));
    }
    char *mr = malloc((size_t)ns + 1), **dn = d ? (nm ? nm : site_names(S, ns)) : nullptr;
    if (d) map_read(S, ns, mr);
    for (int i = 0; d && i < ns; i++)   /* (mapred: read by map-sized reductions, kept f32 by the search) */
    {
        char gm[48] = "";
        if (S[i].t && S[i].t->op == OP_MATMUL) {   /* (a GEMM: its role, and a gradient's forward GEMM by site index) */
            int64_t par;
            const int ro = nwc_mm_role(S[i].t->a[4], &par);
            if (ro) snprintf(gm, sizeof gm, " gemm=%s parent=%lld", ro == 1 ? "dgrad" : "wgrad", (long long)par - 1);
            else snprintf(gm, sizeof gm, " gemm=fwd");
        }
        fprintf(d, "%d %s %c %lld%s%s %s%s key=%s\n", i, skn[S[i].kind], o[i], (long long)site_vox(&S[i]), head[i] ? " head" : "", mr[i] ? " mapred" : "",
                S[i].t ? site_op(&S[i], op, sizeof op) : "-", gm, dn[i]);
    }
    if (d) fclose(d);
    char **fr = dn ? dn : nm;
    for (int i = 0; fr && i < ns; i++) free(fr[i]);
    free(fr);
    free(mr);
    free(head);
    return o;
}

nt_node **nwc_prec_roots(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets)
{
    nt_node **r = malloc((size_t)nr * sizeof *r);
    memcpy(r, roots, (size_t)nr * sizeof *r);
    site *S;
    const int ns = sites_of(&S);
    if (!ns) return free(S), r;
    const char *fe = getenv("NWC_PREC_FORCE");
    if (fe && *fe) {
        char *as = forced(ns, S);
        apply(as, nr, r, nullptr);
        return free(as), free(S), r;
    }
    const int bk = nwc_backend(), au = nwc_prec_auto();
    const char *ce = getenv("NWC_PREC_CACHE");
    const int fresh = ce && !strcmp(ce, "0");   /* (the file not read: search again, once a process) */
    char knobs[168];
    knobs_of(knobs, sizeof knobs - 8);
    if (au) strcat(knobs, ";auto");
    const uint64_t h = fingerprint(nr, roots, kinds, targets, knobs);
    const char *as = nullptr;
    for (int i = 0; i < nmemo && !as; i++)
        if (memo[i].h == h && (int)strlen(memo[i].as) == ns) as = memo[i].as;
    if (!as && au) {
        char *got = auto_choice(nr, roots, kinds, targets, S, ns);
        if (nmemo == 64) free(memo[--nmemo].as);
        memmove(memo + 1, memo, (size_t)nmemo * sizeof *memo);
        memo[0].h = h, memo[0].as = got, nmemo++;
        as = got;
    }
    if (!as) {
        if (verbose()) fprintf(stderr, "nwc prec: signature %016llx, sites %016llx, %d sites, device %016llx\n", (unsigned long long)signature(nr, roots, kinds), (unsigned long long)site_sig(nr, kinds, S, ns), ns, (unsigned long long)(nwc_backend() == BK_GPU ? nwc_dev_key() : 0));
        char *key = nwc_graph_key(nr, roots, kinds, targets, bk);
        key = realloc(key, strlen(key) + strlen(knobs) + 1), strcat(key, knobs);
        char *path = nwc_prec_path(key), *got = nullptr, *line = nullptr;
        size_t cap = 0;
        FILE *f = fresh ? nullptr : fopen(path, "r");
        if (f) {
            if (getline(&line, &cap, f) > 0 && (int)strcspn(line, "\n") == ns) line[ns] = 0, got = dupas(line);
            free(line), fclose(f);
        }
        if (!got && nt_devices() > 1) {   /* (the search runs on one device: f32 until a run without NWC_DEVICES has searched) */
            fprintf(stderr, "nwc prec: no choice cached for this graph and NWC_DEVICES > 1: f32\n");
            got = malloc((size_t)ns + 1);
            for (int i = 0; i < ns; i++) got[i] = S[i].kind == S_W ? '8' : 'f';
            got[ns] = 0;
        } else if (!got) {
            const int fz = nwc_freeze_on;
            nwc_freeze_on = 0;
            got = search(nr, roots, kinds, targets, S, ns);
            nwc_freeze_on = fz, nsearch += got != nullptr;
            char tp[1400];
            if (!got) got = nwc_prec_auto() ? auto_choice(nr, roots, kinds, targets, S, ns) : nwc_prec_ref(S, ns);   /* (no search: not kept in the file) */
            else if ((f = nwc_cache_wopen(path, tp, sizeof tp))) fprintf(f, "%s\n", got), nwc_cache_wclose(f, tp, path);
        }
        free(path);
        if (nmemo == 64) free(memo[--nmemo].as);
        memmove(memo + 1, memo, (size_t)nmemo * sizeof *memo);
        memo[0].h = h, memo[0].as = got, nmemo++;
        as = got;
        free(key);
    }
    char *ov = site_set(nr, roots, kinds, S, ns, as);
    if (ov) as = ov;
    snprintf(last, sizeof last, "%s", as);
    note_trained(nr, kinds, S, ns, as);
    apply(as, nr, r, nullptr);
    free(ov), free(S);
    return r;
}

void *nwc_prec_plain(int nr, nt_node **roots)
{
    site *S;
    const int ns = sites_of(&S);
    char *as = malloc((size_t)ns + 1);
    for (int i = 0; i < ns; i++) as[i] = S[i].kind == S_W ? '8' : 'f';
    as[ns] = 0;
    ulog *u = calloc(1, sizeof *u);
    apply(as, nr, roots, u);
    free(as), free(S);
    return u;
}
void nwc_prec_undo(void *u)
{
    undo(u);
    free(u);
}
