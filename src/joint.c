/* The joint search (NWC_JOINT=1, or NWC_PREC=search with NWC_GRAPHOPT=search; docs/joint.md).

   The passes otherwise decide in sequence, each holding the others fixed: graphopt rewrites at a placeholder precision, prec.c
   picks formats on the rewritten graph under schedule 0, the schedule search (fusion: recompute / store, operand absorption,
   group-norm epilogues; Winograd or the direct conv; GEMM or direct; layouts) runs on whatever precision came out, and the
   memory plan fits what is left. Here one search covers the product:

   1. graphs: the step's own, and the rewrite graphopt proposes (its extraction, rules backward-eliminated under the model
      below, not accepted by graphopt's own threshold);
   2. precisions: per graph, prec.c's calibration (each site's error at bf16 / fp8 / mx4 on the step's batch, its own graph's
      tensors: a rewrite changes which tensors are there and what they hold) and its candidates, plus all-f32;
   3. every (graph, precision) is lowered dry and costed by the model; the best few then get a coordinate search over the
      schedule bits (SC_*), each lowered and costed, a program that would not fit in device memory dropped;
   4. validation: the f32 reference is built, timed kernel by kernel (calibrating the model) and runs prec.c's training A/B
      reference; then, best model cost first, candidates are built (cached kernel tiles), timed (and each kernel timed,
      recalibrating the model, every remaining candidate re-costed: kernels already measured cost what they measured), and a
      candidate 3% faster than the best so far runs the A/B (prec.c's: outputs averaged over the last half of NWC_PREC_STEPS
      steps within NWC_PREC_TOL, or twice f32's own deviation). Up to NWC_JOINT_TOPK (4) candidates, stopping early when the
      model says none left can win; NWC_JOINT_MS (300000) bounds the whole search (a build is not begun past it);
   5. the choice (graph, precision string, schedule) is cached per graph key and device in <cache>/joint (the rewrite as
      graphopt's plan file beside it) and in memory per graph fingerprint; later steps replay it and the program is lowered
      under its schedule (the tuner then tunes the winner's kernels as usual).

   The model: a kernel costs its measured time when its signature (kind, shapes, geometry, formats, expression) was timed
   before on this device (the search's per-kernel timing, or the tuner's), else launch + its roofline time (max of DRAM
   bytes / bandwidth and MACs / the precision's tensor rate) times its class's measured inefficiency (class: kernel kind x
   precision, Winograd apart); a program costs the sum times the measured ratio of whole-program to summed kernel time, plus
   the memory plan's recompute / offload estimate. Measurements persist in <cache>/tune (NWC_JOINT_KT), so the model improves
   across nets. graphopt's backward elimination costs its lowerings with the same model here (NWC_GRAPHOPT_COST=measured:
   in plain NWC_GRAPHOPT too).

   NWC_JOINT_DIMS: letters of the dimensions searched (g graph, p precision, s schedule; default gps). NWC_JOINT_VERBOSE=1
   reports; NWC_JOINT_CACHE=0 searches again. */
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "joint.h"
#include "prec.h"

static double envf(const char *n, double d)
{
    const char *e = getenv(n);
    return e && *e ? atof(e) : d;
}
static int verbose(void)
{
    const char *e = getenv("NWC_JOINT_VERBOSE");
    return e && *e && strcmp(e, "0");
}
static int gaveup;
int nwc_joint_gaveup(void) { return gaveup; }
int nwc_joint_on(void)
{
    if (gaveup) return 0;
    const char *e = getenv("NWC_JOINT");
    if (e && *e) return strcmp(e, "0") != 0 && nwc_backend() != BK_REF;
    const char *p = getenv("NWC_PREC"), *g = getenv("NWC_GRAPHOPT");
    return p && !strcmp(p, "search") && g && !strcmp(g, "search") && nwc_backend() != BK_REF;
}
static char last[1200];   /* (the last choice's report) */
static int dim(char c)
{
    const char *e = getenv("NWC_JOINT_DIMS");
    return !e || !*e || strchr(e, c);
}

/* ---- the cost model ---- */
enum { NCLS = 13 * 4 };
typedef struct { uint64_t sig; float t; uint8_t tuner; } ktent;
static struct {
    int init;
    ktent *e;
    size_t cap, n;
    double st[NCLS], sr[NCLS];   /* per class: measured time less launches, roofline time */
    int cnt[NCLS];
    double gsum, gn;             /* whole-program / summed kernel time */
    double bw, rate[3], launch;
    char *path;
} M;
static const double prior[13] = {1.3, 1.5, 1.5, 1.8, 1.8, 2.5, 1.3, 1.5, 1.6, 1.5, 1.5, 1.5, 1.5};

/* a kernel's identity for timing: what it computes and how (not its slots' numbers, which differ between programs) */
static uint64_t ksig(const jprog *p, const kern *k)
{
    uint64_t h = 1469598103934665603ull;
#define MIX(x) (h = (h ^ (uint64_t)(x)) * 0x100000001b3ull)
    MIX(k->kind), MIX(k->rank), MIX(k->nred), MIX(k->redop);
    for (int d = 0; d < k->rank; d++) MIX(k->shape[d]);
    for (int d = 0; d < k->nred; d++) MIX(k->red[d]);
    MIX(k->gb), MIX(k->gm), MIX(k->gn), MIX(k->gk);
    for (int d = 0; d < 16; d++) MIX(k->dc[d]);
    for (int d = 0; d < 9; d++) MIX(k->dph[d]);
    MIX(k->dfma), MIX(k->dw), MIX(k->wino), MIX(k->nxo), MIX(k->nst), MIX(k->dmx), MIX(k->w8), MIX(k->dsp), MIX(k->qo);
    MIX(!!k->qseed), MIX(!!k->sqseed), MIX(!!k->sxl), MIX(!!k->msk), MIX(k->s2d), MIX(k->cs[0]), MIX(k->cs[1]), MIX(k->cs[2]), MIX(k->rbf), MIX(k->fast), MIX(k->rperm), MIX(k->fastf);
    MIX((int64_t)k->rbytes), MIX((int64_t)k->rmacs);
    const jslot *o = &p->slot[k->out];
    MIX(o->dt), MIX(o->cl), MIX(o->numel);
    for (int i = 0; i < k->p.n; i++) {
        const xn *x = &k->p.x[i];
        MIX(x->k | x->ty << 8 | x->op << 16);
        if (x->k == X_LOAD) {
            const jslot *q = &p->slot[x->a];
            MIX(q->dt), MIX(q->cl), MIX(q->numel), MIX(q->kind == SB_TEMP), MIX(x->b);
        } else MIX(x->a), MIX(x->b), MIX(x->c);
        uint64_t f;
        memcpy(&f, &x->f, 8), MIX(f), MIX(x->i);
    }
    MIX(k->root);
#undef MIX
    return h | 1;
}
static int kcls(const kern *k, int gbf)
{
    int base = k->kind, bf = 0;   /* K_MAP .. K_ATTN 0..7; 8 Winograd, 9 a map with a reduction, 10 depthwise */
    if (k->kind == K_CONV || k->kind == K_CONVW) bf = k->rbf > 3 ? 3 : k->rbf;
    else if (k->kind == K_GEMM) bf = gbf;
    else if (k->kind == K_ATTN) bf = nwc_attn_tc(k) ? nwc_attn_f8(k) ? 2 : 1 : 0;
    if (k->kind == K_CONV && nwc_conv_wino(k)) base = 8;
    else if (k->kind == K_MAP && k->dw) base = 10;
    else if (k->kind == K_MAP && k->nred) base = 9;
    return base * 4 + bf;
}
static void kt_put(uint64_t sg, float t, int tu);
static void m_init(void)
{
    if (M.init) return;
    M.init = 1;
    nwc_roofline(&M.bw, M.rate);
    M.launch = nwc_backend() == BK_GPU ? 3e-6 : 2e-6;
    const char *kp = getenv("NWC_JOINT_KT");   /* (a table of one's own: measurements) */
    M.path = kp && *kp ? strdup(kp) : nwc_cache_dev_path("tune", "joint kernel times v1");
    FILE *f = fopen(M.path, "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof line, f)) {
        unsigned long long sg;
        double t, r;
        int c, tu;
        if (sscanf(line, "k %llx %lg %d %lg %d", &sg, &t, &c, &r, &tu) == 5 && c >= 0 && c < NCLS) {
            kt_put(sg, (float)t, tu);
            if (!tu) M.st[c] += fmax(t - M.launch, 0), M.sr[c] += r, M.cnt[c]++;
        } else if (sscanf(line, "g %lg", &t) == 1 && t > 0.3 && t < 3) M.gsum += t, M.gn++;
    }
    fclose(f);
}
/* the measured time of a kernel signature (the latest event-timed one, else the tuner's), or 0: a hash table over the entries */
static size_t *hix, hcap;
static void kt_put(uint64_t sg, float t, int tu)
{
    if (M.n == M.cap) M.e = realloc(M.e, (M.cap = M.cap ? 2 * M.cap : 4096) * sizeof *M.e);
    if (2 * (M.n + 1) > hcap) {
        free(hix), hcap = hcap ? 2 * hcap : 8192, hix = calloc(hcap, sizeof *hix);
        for (size_t i = 0; i < M.n; i++) {
            size_t h = M.e[i].sig & (hcap - 1);
            while (hix[h]) h = (h + 1) & (hcap - 1);
            hix[h] = i + 1;
        }
    }
    size_t h = sg & (hcap - 1);
    while (hix[h] && M.e[hix[h] - 1].sig != sg) h = (h + 1) & (hcap - 1);
    if (hix[h]) {   /* (one entry a signature: an event time replaces any, a tuner's only a tuner's) */
        ktent *e = &M.e[hix[h] - 1];
        if (tu <= e->tuner) e->t = t, e->tuner = (uint8_t)tu;
        return;
    }
    M.e[M.n] = (ktent){sg, t, (uint8_t)tu};
    hix[h] = ++M.n;
}
static double kt_get(uint64_t sg)
{
    if (!hcap) return 0;
    size_t h = sg & (hcap - 1);
    while (hix[h]) {
        if (M.e[hix[h] - 1].sig == sg) return M.e[hix[h] - 1].t;
        h = (h + 1) & (hcap - 1);
    }
    return 0;
}
static double kroof(const kern *k, int gbf)
{
    const int c = kcls(k, gbf) & 3;
    return fmax(k->rbytes / M.bw, k->rmacs / M.rate[c > 2 ? 2 : c]);
}
static double eff(int c)
{
    const double r0 = 2e-3;   /* the prior weighs as 2 ms of roofline time */
    return (M.st[c] + prior[c / 4] * r0) / (M.sr[c] + r0);
}
static int gemm_bf(void)
{
    const char *g = getenv("NWC_GEMM");
    return g && !strcmp(g, "bf16");
}
void nwc_kt_note(const jprog *p, int i, double t, int tuner)
{
    m_init();
    const kern *k = &p->k[i];
    const int gbf = gemm_bf(), c = kcls(k, gbf);
    const double r = kroof(k, gbf);
    const uint64_t sg = ksig(p, k);
    kt_put(sg, (float)t, tuner);
    if (!tuner) M.st[c] += fmax(t - M.launch, 0), M.sr[c] += r, M.cnt[c]++;
    FILE *f = fopen(M.path, "a");
    if (f) fprintf(f, "k %016llx %.4g %d %.4g %d\n", (unsigned long long)sg, t, c, r, tuner), fclose(f);
}
static void g_note(double g)
{
    if (!(g > 0.3 && g < 3)) return;
    M.gsum += g, M.gn++;
    FILE *f = fopen(M.path, "a");
    if (f) fprintf(f, "g %.4f\n", g), fclose(f);
}
static double gfac(void) { return M.gn ? M.gsum / M.gn : 1.0; }

/* a lowering's kernels as the model sees them (re-costed after each measurement without lowering again) */
typedef struct { uint64_t sig; float roof; uint8_t cls; } kfeat;
static kfeat *feats(const jprog *p)
{
    m_init();
    const int gbf = gemm_bf();
    kfeat *f = malloc(((size_t)p->nk + 1) * sizeof *f);
    for (int i = 0; i < p->nk; i++) f[i] = (kfeat){ksig(p, &p->k[i]), (float)kroof(&p->k[i], gbf), (uint8_t)kcls(&p->k[i], gbf)};
    return f;
}
static double cost_feats(const kfeat *f, int n, int *known)
{
    double t = 0;
    int kn = 0;
    for (int i = 0; i < n; i++) {
        const double m = kt_get(f[i].sig);
        if (m > 0) t += m, kn++;
        else t += M.launch + eff(f[i].cls) * f[i].roof;
    }
    if (known) *known = kn;
    return t * gfac();
}
double nwc_cost_prog(const jprog *p)
{
    kfeat *f = feats(p);
    const double t = cost_feats(f, p->nk, nullptr) + p->mem.extra_s;
    free(f);
    return t;
}

/* ---- the search ---- */
typedef struct {
    int g, sc;
    char *as;
    kfeat *kf;
    int nk, done, ab;
    uint64_t sig;
    double model, t, extra, ut;   /* (ut: the trial's time in kernels the tuner had no choice for: at their defaults) */
    size_t arena;
} cand;
typedef struct { cand *v; int n, cap; } clist;
static cand *cl_add(clist *L, cand c)
{
    if (L->n == L->cap) L->v = realloc(L->v, (size_t)(L->cap = L->cap ? 2 * L->cap : 64) * sizeof *L->v);
    L->v[L->n] = c;
    return &L->v[L->n++];
}
static char *dups(const char *s) { return strcpy(malloc(strlen(s) + 1), s); }

/* the device memory a program may take: as the schedule search judges it (a candidate's arena, with room for the build) */
static double free_mem(void)
{
    if (nwc_backend() != BK_GPU) return 1e30;
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    return (double)fr;
}

typedef struct {
    ptrial *T;
    int nr, ng;
    nt_node **G[2];          /* each graph's roots, trial order */
    psite *S[2];
    int ns;
    const int *kinds;
    nt_node *const *targets;
    clist L;
    double fr;
    int nlow;
    float *refo[2];          /* each graph's f32 outputs over the trial's steps: its candidates' A/B reference (null: not run yet) */
} jctx;

/* lower (g, as, sc) dry and cost it: its index in the list (the one listed already when it is the same program), -1 when it does
   not fit */
static int consider(jctx *X, int g, const char *as, int sc)
{
    for (int i = 0; i < X->L.n; i++)
        if (X->L.v[i].g == g && X->L.v[i].sc == sc && !strcmp(X->L.v[i].as, as)) return i;
    void *u = nwc_prec_log();
    nt_node **r = malloc((size_t)X->nr * sizeof *r);
    memcpy(r, X->G[g], (size_t)X->nr * sizeof *r);
    nwc_prec_apply(as, X->nr, r, u);
    const int *tk;
    nt_node *const *tg;
    nwc_ptrial_kinds(X->T, &tk, &tg);   /* (the trial's order: so are r) */
    char *key = nwc_graph_key(X->nr, r, tk, tg, nwc_backend());
    jprog *p = nwc_lower(X->nr, r, tk, tg, nwc_backend(), key, sc);
    free(key);
    nwc_prec_undo(u);
    free(r);
    X->nlow++;
    const uint64_t sg = nwc_prog_sig(p) ^ (uint64_t)g * 0x9e3779b97f4a7c15ull;
    for (int i = 0; i < X->L.n; i++)
        if (X->L.v[i].sig == sg && !strcmp(X->L.v[i].as, as)) { nwc_prog_free(p); return i; }
    if ((double)p->arena_bytes * 2.2 + 256e6 > X->fr) { nwc_prog_free(p); return -1; }
    cand c = {.g = g, .sc = sc, .as = dups(as), .kf = feats(p), .nk = p->nk, .sig = sg, .arena = p->arena_bytes};
    c.extra = p->mem.extra_s, c.model = cost_feats(c.kf, c.nk, nullptr) + c.extra;
    nwc_prog_free(p);
    cl_add(&X->L, c);
    return X->L.n - 1;
}
/* a candidate of the same graph and precision was timed already */
static int gp_timed(const jctx *X, const cand *c)
{
    for (int i = 0; i < X->L.n; i++)
        if (X->L.v[i].done && X->L.v[i].g == c->g && !strcmp(X->L.v[i].as, c->as)) return 1;
    return 0;
}
static int lv(char c) { return c == 'b' ? 1 : c == '8' ? 2 : c == '4' ? 3 : 0; }
/* the A/B of a candidate's graph and precision, at any schedule: 0 not run, 1 passed, 2 failed, 3 ruled out (every site at least
   as coarse as in a precision that failed, on either graph: the rewrites are exact or nearly, the formats' error what fails) */
static int ab_known(const jctx *X, const cand *c)
{
    for (int i = 0; i < X->L.n; i++)
        if (X->L.v[i].ab && X->L.v[i].g == c->g && !strcmp(X->L.v[i].as, c->as)) return X->L.v[i].ab;
    for (int i = 0; i < X->L.n; i++) {
        if (X->L.v[i].ab != 2 || X->L.v[i].g != c->g) continue;   /* (per graph: its own reference, its own sites) */
        const char *f = X->L.v[i].as;
        int ge = 1;
        for (int k = 0; f[k] && ge; k++) ge = lv(c->as[k]) >= lv(f[k]);
        if (ge) return 3;
    }
    return 0;
}
static void recost(jctx *X)
{
    for (int i = 0; i < X->L.n; i++) X->L.v[i].model = cost_feats(X->L.v[i].kf, X->L.v[i].nk, nullptr) + X->L.v[i].extra;
}
/* build and time a candidate (its kernels timed one by one too: the model's calibration); the program kept for the A/B */
static jprog *measure(jctx *X, cand *c, double *t)
{
    c->done = 1, *t = INFINITY;
    if (c->arena && (double)c->arena + 768e6 > free_mem()) return nullptr;   /* (no room now: the device is shared, or the parameters grew) */
    jprog *p = nwc_ptrial_build(X->T, X->G[c->g], c->as, c->sc);
    *t = nwc_ptrial_time(X->T, p, X->G[c->g], c->as);
    if (nwc_backend() == BK_GPU) {
        double *kt = malloc(((size_t)p->nk + 1) * sizeof *kt), sum = 0;
        void *u = nwc_prec_log();
        nt_node **r = malloc((size_t)X->nr * sizeof *r);
        memcpy(r, X->G[c->g], (size_t)X->nr * sizeof *r);
        nwc_prec_apply(c->as, X->nr, r, u);
        nwc_jit_time_kernels(p, X->nr, r, kt, 2);
        nwc_prec_undo(u);
        free(r);
        c->ut = 0;
        for (int i = 0; i < p->nk; i++)
            if (kt[i] < 1e29) nwc_kt_note(p, i, kt[i], 0), sum += kt[i], c->ut += p->k[i].untuned ? kt[i] : 0;
        if (sum > 0) g_note(*t / sum);
        free(kt);
    }
    c->done = 1, c->t = *t;
    return p;
}
/* a candidate's A/B deviation, against the f32 step of its own graph, as when prec.c searches the graph graphopt chose (the
   rewrites are exact up to rounding: what the check bounds is the precisions'); inf: no room to run that reference */
static double ab_dev(jctx *X, jprog *p, const cand *c, const char *ref)
{
    if (!X->refo[c->g]) {
        if (c->arena && (double)c->arena + 768e6 > free_mem()) return INFINITY;
        jprog *q = nwc_ptrial_build(X->T, X->G[c->g], ref, c->sc);
        nwc_ptrial_ref_rerun(X->T, q, X->G[c->g], ref);
        nwc_jit_drop(q);
        X->refo[c->g] = malloc(nwc_ptrial_ref_size(X->T) * sizeof(float));
        nwc_ptrial_ref_get(X->T, X->refo[c->g]);
    }
    nwc_ptrial_ref_set(X->T, X->refo[c->g]);
    return nwc_ptrial_dev(X->T, p, X->G[c->g], c->as);
}
static int by_model(const void *a, const void *b)
{
    const double x = ((const cand *)a)->model, y = ((const cand *)b)->model;
    return x < y ? -1 : x > y;
}

/* the search runs f32 programs (the calibration's, the reference's): where the step fits in bf16 alone they do not (mega2 at its patch
   on 16 GB: 18.2 GB at the least, and the run ended there). Then it is off for the rest of the run, and every step takes what it takes
   without NWC_JOINT: each site's format from the table or the rules, a schedule as NWC_SEARCH has it */
static void give_up(const double gb[2])
{
    gaveup = 1;
    snprintf(last, sizeof last, "nwc joint: not searched: its f32 program needs %.2f GB at the least, parameters included, and there are %.2f", gb[0], gb[1]);
    fprintf(stderr, "%s; off for this run, the formats %s instead\n", last, nwc_prec_auto() ? "by NWC_PREC=auto" : "as NWC_ACT and NWC_GEMM say");
    if (nwc_prec_auto() && !getenv("NWC_GEMM")) setenv("NWC_GEMM", "bf16", 1);   /* (as nt_step_begin does for auto) */
}

typedef struct { int g, sc; char *as; void *plan; char rep[1024]; } choice;

static choice search(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets)
{
    const double t0 = nwc_prec_now(), budget = envf("NWC_JOINT_MS", 300000) / 1e3;
    const int topk = (int)envf("NWC_JOINT_TOPK", 4), vb = verbose(), gpu = nwc_backend() == BK_GPU;
    jctx X = {.nr = nr, .kinds = kinds, .targets = targets, .fr = free_mem()};
    X.T = nwc_ptrial_new(nr, roots, kinds, targets);
    m_init();
    choice ch = {0};
    /* 1. graphs, 2. their precisions */
    X.ns = nwc_psites(nr, roots, &X.S[0]);
    X.G[0] = malloc((size_t)nr * sizeof *X.G[0]);
    nwc_ptrial_order(X.T, roots, X.G[0]);
    X.ng = 1;
    char *ref = nwc_prec_ref(X.S[0], X.ns);
    double gb[2] = {0};
    {
        void *u = nwc_prec_log();
        nt_node **r = malloc((size_t)nr * sizeof *r);
        memcpy(r, X.G[0], (size_t)nr * sizeof *r);
        nwc_prec_apply(ref, nr, r, u);
        const int *tk;
        nt_node *const *tg;
        nwc_ptrial_kinds(X.T, &tk, &tg);
        const int fits = nwc_jit_trial_fits(nr, r, tk, tg, 0, gb);
        nwc_prec_undo(u), free(r);
        if (!fits || (dim('p') && !nwc_prec_calibrate(X.T, X.G[0], X.S[0], X.ns, gb))) {
            free(X.G[0]), free(X.S[0]), nwc_ptrial_free(X.T);
            give_up(gb);
            return ch.as = ref, ch.sc = -1, ch;
        }
    }
    const double t_cal = nwc_prec_now() - t0;
    void *gp = dim('g') ? nwc_gopt_propose(nr, roots, kinds, targets) : nullptr;
    const double t_gopt = nwc_prec_now() - t0 - t_cal;
    if (gp) {
        nt_node **r2 = malloc((size_t)nr * sizeof *r2);
        nwc_gopt_replay(gp, nr, r2);
        X.G[1] = malloc((size_t)nr * sizeof *X.G[1]);
        nwc_ptrial_order(X.T, r2, X.G[1]);
        nwc_psites(nr, r2, &X.S[1]);
        free(r2);
        if (!dim('p') || nwc_prec_calibrate(X.T, X.G[1], X.S[1], X.ns, gb)) X.ng = 2;
        else free(X.G[1]), free(X.S[1]), nwc_gopt_free(gp), gp = nullptr;   /* (the rewritten graph's does not fit: the step's own alone) */
    }
    /* 3. the model: every (graph, precision) at schedule 0, then the schedule bits on the best few */
    const double t_m0 = nwc_prec_now();
    for (int g = 0; g < X.ng; g++) {
        consider(&X, g, ref, 0);
        if (!dim('p')) continue;
        char *cn[NWC_PREC_NC];
        nwc_prec_cands(X.S[g], X.ns, nullptr, cn);
        for (int c = 0; c < NWC_PREC_NC; c++) consider(&X, g, cn[c], 0), free(cn[c]);
    }
    const int nps = X.L.n;
    if (gpu && dim('s') && X.L.n) {
        cand *base = malloc((size_t)X.L.n * sizeof *base);
        memcpy(base, X.L.v, (size_t)X.L.n * sizeof *base);
        qsort(base, (size_t)X.L.n, sizeof *base, by_model);
        const int nb = X.L.n < 3 ? X.L.n : 3;
        const double mbud = budget * 0.25;
        for (int b = 0; b < nb && nwc_prec_now() - t0 < mbud; b++) {
            int sc = 0;
            double bm = base[b].model;
            for (int round = 0, better = 1; better && round < 2; round++) {
                better = 0;
                int bsc = sc;
                for (int bit = 0; bit < SC_NBITS && nwc_prec_now() - t0 < mbud; bit++) {
                    const int ci = consider(&X, base[b].g, base[b].as, sc ^ (1 << bit));
                    if (ci >= 0 && X.L.v[ci].model < bm * 0.995) bm = X.L.v[ci].model, bsc = sc ^ (1 << bit), better = 1;
                }
                sc = bsc;
            }
        }
        free(base);
    }
    const double t_model = nwc_prec_now() - t_m0;
    /* 4. validation */
    int ri = consider(&X, 0, ref, 0);   /* (a listed candidate; -1: listed as not fitting, then timed outside the list) */
    double tr = 0;
    {
        cand tmp = {.g = 0, .sc = 0, .as = ref};
        jprog *p = measure(&X, ri >= 0 ? &X.L.v[ri] : &tmp, &tr);
        if (!p) {   /* the reference does not fit beside what the device holds: no search, the plain step */
            fprintf(stderr, "nwc joint: the f32 program does not fit in device memory now: not searched\n");
            for (int i = 0; i < X.L.n; i++) free(X.L.v[i].as), free(X.L.v[i].kf);
            free(X.L.v);
            for (int g = 0; g < X.ng; g++) free(X.G[g]), free(X.S[g]);
            nwc_ptrial_free(X.T);
            if (gp) nwc_gopt_free(gp);
            ch.as = ref, ch.sc = -1;
            snprintf(ch.rep, sizeof ch.rep, "nwc joint: not searched (no room for the f32 program)");
            return ch;
        }
        nwc_ptrial_reference(X.T, p, X.G[0], ref);
        nwc_jit_drop(p);
        X.refo[0] = malloc(nwc_ptrial_ref_size(X.T) * sizeof(float));
        nwc_ptrial_ref_get(X.T, X.refo[0]);
        if (ri >= 0) X.L.v[ri].ab = 1;
    }
    const double lim = nwc_ptrial_lim(X.T);
    recost(&X);
    double best = tr, bdev = 0, cmax = nwc_prec_now() - t0 - t_cal - t_gopt - t_model;
    int wi = ri, nmeas = 0, nab = 0, nref = 0;
    char log[4096] = "";
    int lo = 0;
    /* (one candidate: built, timed; the A/B unless its graph and precision passed or failed it already, at another schedule) */
#define TRY(ci, label)                                                                                                             \
    do {                                                                                                                           \
        cand *c = &X.L.v[ci];                                                                                                      \
        const double tb = nwc_prec_now();                                                                                          \
        double t, d = -1;                                                                                                          \
        jprog *p = measure(&X, c, &t);                                                                                             \
        if (!p) break;                                                                                                             \
        int ab = ab_known(&X, c);                                                                                                  \
        if (t < 0.97 * best && !ab) d = ab_dev(&X, p, c, ref), nab++, ab = d <= lim ? 1 : 2;                    \
        c->ab = ab;                                                                                                                \
        const int won = t < 0.97 * best && ab == 1;                                                                                \
        if (won) best = t, bdev = d >= 0 ? d : bdev, wi = ci;                                                                      \
        nwc_jit_drop(p);                                                                                                           \
        if (nwc_prec_now() - tb > cmax) cmax = nwc_prec_now() - tb;                                                                \
        if (lo < (int)sizeof log - 200)                                                                                            \
            lo += snprintf(log + lo, sizeof log - (size_t)lo, "\n  %s graph %d sched %d model %.3f ms, measured %.3f ms%s", label, \
                           c->g, c->sc, c->model * 1e3, t * 1e3, won ? ", best" : ab == 2 ? ", over the tolerance" : "");          \
        if (vb)                                                                                                                    \
            fprintf(stderr, "nwc joint: %s graph %d sched %d %s: model %.3f ms, %.3f ms, deviation %.2e%s\n", label, c->g, c->sc,  \
                    c->as, c->model * 1e3, t * 1e3, d, ab == 2 ? " (over)" : won ? " (best)" : "");                                \
        recost(&X);                                                                                                                \
    } while (0)
    /* 4a. the best few (graph, precision) pairs by the model, each at its best schedule by the model and A/B-checked once (the
       schedules of the winner are 4b's) */
    for (int g = 1; g < X.ng; g++) {   /* each rewritten graph at f32 (no A/B to fail: what graphopt alone would be timed on) */
        const int gi = consider(&X, g, ref, 0);
        if (gi >= 0 && !X.L.v[gi].done && nwc_prec_now() - t0 + cmax <= budget) TRY(gi, "graph");
    }
    while (nmeas < topk) {
        int bi = -1;
        for (int i = 0; i < X.L.n; i++)
            if (!X.L.v[i].done && ab_known(&X, &X.L.v[i]) < 2 && !gp_timed(&X, &X.L.v[i]) && (bi < 0 || X.L.v[i].model < X.L.v[bi].model)) bi = i;
        if (bi < 0) break;
        if (wi >= 0 && X.L.v[bi].model > X.L.v[wi].model * 1.10) break;   /* (the model: nothing left that could win) */
        if (nwc_prec_now() - t0 + cmax > budget) break;
        TRY(bi, "candidate");
        nmeas++;
    }
    /* 4b. the winner's schedule refined on the device, one bit at a time from its own (its graph and precision passed: a schedule
       changes how, not in what format, it computes). The first round times every bit, as the sequential schedule search does: the
       model ranks schedules worst (Winograd against direct convolution above all); the second only those the model does not rule
       out */
    for (int round = 0, better = 1; better && round < 2 && wi >= 0 && gpu && dim('s'); round++) {
        better = 0;
        for (int bit = 0; bit < SC_NBITS; bit++) {
            if (nwc_prec_now() - t0 + cmax > budget) break;
            const int w0 = wi, ci = consider(&X, X.L.v[wi].g, X.L.v[wi].as, X.L.v[wi].sc ^ (1 << bit));
            if (ci < 0 || X.L.v[ci].done || (round && X.L.v[ci].model > X.L.v[wi].model * 1.10)) continue;
            TRY(ci, "schedule");
            nref++, better |= wi != w0;
        }
    }
#undef TRY
    /* 4c. the finalists tuned. The trials run on the tuner's cached kernel choices and defaults elsewhere, but a step tunes its
       program: a candidate whose kernels were tuned before (the step's own f32 program, by an earlier run) is timed at its
       best, one new to the tuner at its defaults (hybrid21 infer: the rewritten graph's trial 77.7 ms against the original's
       66.9, tuned ~63 against 66.9; the example's step ranked them so). So the winner and each passing candidate (a checked
       precision, or f32) within NWC_JOINT_TUNE_GAP (30%) of it, the closest NWC_JOINT_TUNE (3) of distinct graph and precision
       first, are built as a step would (their kernels tuned: the winner's tuning is the step's own, done here) and timed again;
       the fastest wins (by 1%: ties keep the trial's winner). A finalist is not tuned (tens of seconds) when it could not win
       even if tuning made its untuned kernels NWC_JOINT_TUNE_GAIN (35%) faster: hybrid21's rewrite went 95.7 -> 82.3 ms */
    int ntune = 0;
    if (wi >= 0 && gpu) {
        const int nfin = (int)envf("NWC_JOINT_TUNE", 3);
        const double gap = envf("NWC_JOINT_TUNE_GAP", 0.3), gain = envf("NWC_JOINT_TUNE_GAIN", 0.35);
        int fin[16], nf = 0;
        fin[nf++] = wi;
        while (nf < nfin + 1 && nf < 16) {   /* (the winner, then up to nfin others, nearest first) */
            int bi = -1;
            for (int i = 0; i < X.L.n; i++) {
                const cand *c = &X.L.v[i];
                if (!c->done || !(c->t <= X.L.v[wi].t * (1 + gap)) || !(c->ab == 1 || !strcmp(c->as, ref))) continue;
                int dup = 0;
                for (int f = 0; f < nf && !dup; f++) dup = X.L.v[fin[f]].g == c->g && !strcmp(X.L.v[fin[f]].as, c->as);
                if (!dup && (bi < 0 || c->t < X.L.v[bi].t)) bi = i;
            }
            if (bi < 0) break;
            fin[nf++] = bi;
        }
        double tbest = INFINITY;
        int fw = wi;
        for (int f = 0; f < nf && (nf > 1); f++) {
            if (f && nwc_prec_now() - t0 + 2 * cmax > budget) break;
            const double tb = nwc_prec_now();
            cand *c = &X.L.v[fin[f]];
            const double t_trial = c->t;
            if (f && t_trial - gain * c->ut >= 0.99 * tbest) {
                if (vb) fprintf(stderr, "nwc joint: not tuned graph %d sched %d: trial %.3f ms, %.3f ms of it untuned: cannot beat %.3f ms\n", c->g, c->sc, t_trial * 1e3, c->ut * 1e3, tbest * 1e3);
                continue;
            }
            double t;
            nwc_trial_tune = 1;
            jprog *p = measure(&X, c, &t);
            nwc_trial_tune = 0;
            c->t = t_trial;   /* (the trial's time stays the candidate's: the ranking above used it) */
            if (!p) continue;
            nwc_jit_drop(p);
            ntune++;
            if (f == 0 ? t < tbest : t < 0.99 * tbest) tbest = t, fw = fin[f];
            if (vb) fprintf(stderr, "nwc joint: tuned graph %d sched %d %s: trial %.3f ms, tuned %.3f ms (%.1f s)%s\n", c->g, c->sc, c->as, t_trial * 1e3, t * 1e3,
                            nwc_prec_now() - tb, fw == fin[f] ? " (best)" : "");
            if (lo < (int)sizeof log - 200)
                lo += snprintf(log + lo, sizeof log - (size_t)lo, "\n  tuned graph %d sched %d trial %.3f ms, tuned %.3f ms%s", c->g, c->sc, t_trial * 1e3, t * 1e3,
                               fw == fin[f] ? ", best" : "");
        }
        if (fw != wi) wi = fw, best = tbest, bdev = 0;
        else if (tbest < INFINITY) best = tbest;
    }
    const cand *w = wi >= 0 ? &X.L.v[wi] : nullptr;
    ch.g = w ? w->g : 0, ch.sc = w ? w->sc : 0, ch.as = dups(w ? w->as : ref);
    if (ch.g == 1) ch.plan = gp, gp = nullptr;
    snprintf(ch.rep, sizeof ch.rep, "nwc joint: %d graphs, %d sites, %d lowerings, %d programs (%d precisions), %d timed (%d schedule refinements, %d tuned), %d A/B; f32 %.3f -> %.3f ms (x%.2f), graph %d, "
             "schedule %d, deviation %.2e; search %.1f s (calibration %.1f, graphopt %.1f, model %.1f)%s",
             X.ng, X.ns, X.nlow, X.L.n, nps, nmeas + nref + 1, nref, ntune, nab, tr * 1e3, best * 1e3, tr / best, ch.g, ch.sc, bdev, nwc_prec_now() - t0, t_cal, t_gopt, t_model, log);
    if (vb) fprintf(stderr, "%s\n", ch.rep);
    if (gp) nwc_gopt_free(gp);
    for (int i = 0; i < X.L.n; i++) free(X.L.v[i].as), free(X.L.v[i].kf);
    free(X.L.v), free(ref);
    for (int g = 0; g < X.ng; g++) free(X.G[g]), free(X.S[g]), free(X.refo[g]);
    nwc_ptrial_free(X.T);
    return ch;
}

/* ---- per graph key ---- */
static struct { uint64_t h; choice c; } memo[32];
static int nmemo, nsearch;
void nwc_joint_reset(void)
{
    for (int i = 0; i < nmemo; i++) free(memo[i].c.as), nwc_gopt_free(memo[i].c.plan);
    nmemo = 0, gaveup = 0;
}
const char *nwc_joint_last(int *searches)
{
    if (searches) *searches = nsearch;
    return last;
}

nt_node **nwc_joint_roots(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, int *sched)
{
    nt_node **r = malloc((size_t)nr * sizeof *r);
    memcpy(r, roots, (size_t)nr * sizeof *r);
    *sched = -1;
    psite *S;
    const int ns = nwc_psites(0, nullptr, &S);
    free(S);
    char knobs[256];
    snprintf(knobs, sizeof knobs, ";joint 2 %s %g %g %d r%d %s %s %s", getenv("NWC_JOINT_DIMS") ? getenv("NWC_JOINT_DIMS") : "gps", envf("NWC_PREC_BUDGET", 0.2),
             envf("NWC_PREC_TOL", 0.01), (int)envf("NWC_PREC_STEPS", 8), (int)envf("NWC_PREC_REPEAT", 2), getenv("NWC_ACT_SR") ? getenv("NWC_ACT_SR") : "", getenv("NWC_GEMM") ? getenv("NWC_GEMM") : "",
             getenv("NWC_GRAPHOPT_EXACT") ? getenv("NWC_GRAPHOPT_EXACT") : "");
    const uint64_t h = nwc_prec_fingerprint(nr, roots, kinds, targets, knobs);
    choice *c = nullptr;
    for (int i = 0; i < nmemo && !c; i++)
        if (memo[i].h == h && (int)strlen(memo[i].c.as) == ns) c = &memo[i].c;
    if (!c) {
        choice got = {0};
        char *key = nwc_graph_key(nr, roots, kinds, targets, nwc_backend());
        key = realloc(key, strlen(key) + strlen(knobs) + 1), strcat(key, knobs);
        char *path = nwc_cache_dev_path("joint", key), gpath[1400];
        snprintf(gpath, sizeof gpath, "%s.g", path);
        const char *ce = getenv("NWC_JOINT_CACHE");
        FILE *f = ce && !strcmp(ce, "0") ? nullptr : fopen(path, "r");
        int ok = 0;
        if (f) {
            char *as = malloc((size_t)ns + 2);
            char fmt[32];
            snprintf(fmt, sizeof fmt, "nwc-joint 1 %%d %%d %%%ds", ns + 1);
            ok = fscanf(f, fmt, &got.g, &got.sc, as) == 3 && (int)strlen(as) == ns && (got.g == 0 || (got.plan = nwc_gopt_load(gpath, nr)));
            fclose(f);
            if (ok) got.as = as, snprintf(got.rep, sizeof got.rep, "nwc joint: cached, graph %d, schedule %d", got.g, got.sc);
            else free(as);
        }
        if (!ok && nt_devices() > 1) {   /* (the search runs on one device) */
            fprintf(stderr, "nwc joint: no choice cached for this graph and NWC_DEVICES > 1: f32\n");
            nwc_psites(0, nullptr, &S);
            got = (choice){.as = nwc_prec_ref(S, ns), .sc = -1};
            free(S);
            ok = 1;
        }
        if (!ok) {
            const int fz = nwc_freeze_on;
            nwc_freeze_on = 0;
            got = search(nr, roots, kinds, targets);
            nwc_freeze_on = fz, nsearch += !gaveup;
            if (gaveup) {   /* (this step's sites: graph.c has them chosen by NWC_PREC auto; where that is off they hold f32) */
                if (!nwc_prec_auto()) nwc_prec_apply(got.as, nr, r, nullptr);
                return free(got.as), free(path), free(key), r;
            }
            if (got.sc >= 0) {
                char tp[1400];
                if ((f = nwc_cache_wopen(path, tp, sizeof tp))) fprintf(f, "nwc-joint 1 %d %d %s\n", got.g, got.sc, got.as), nwc_cache_wclose(f, tp, path);
            }
            if (got.plan) nwc_gopt_save(got.plan, gpath);
        }
        free(path), free(key);
        if (nmemo == 32) --nmemo, free(memo[nmemo].c.as), nwc_gopt_free(memo[nmemo].c.plan);
        memmove(memo + 1, memo, (size_t)nmemo * sizeof *memo);
        memo[0].h = h, memo[0].c = got, nmemo++;
        c = &memo[0].c;
    }
    snprintf(last, sizeof last, "%s", c->rep);
    if (c->g == 1 && c->plan) nwc_gopt_replay(c->plan, nr, r);
    nwc_prec_apply(c->as, nr, r, nullptr);
    *sched = nwc_backend() == BK_GPU && dim('s') ? c->sc : -1;
    return r;
}
