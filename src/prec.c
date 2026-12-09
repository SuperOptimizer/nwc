/* NWC_PREC=search: the compiler picks each site's precision (nwc.h: an activation or gradient NWC_ACT would store, a
   direct conv's weight operand) among f32, bf16, fp8 and mx4, once per graph key and device:
   1. calibration: the all-f32 program runs once on the step's own batch with a sample of every site's tensor as an extra
      output (whole channel blocks: batch 0, a slab of depth slices); each site's relative RMS error in each format
      (the reference's codecs) prunes the formats over NWC_PREC_BUDGET (default 0.2);
   2. candidates: each site at the cheapest format the prune allows, capped at bf16, fp8, or not (mx4), and acts as pruned
      with gradients capped at fp8; each is built (schedule 0, cached tiles) and timed against the all-f32 program;
   3. training A/B: from the same parameters, the f32 program and every faster candidate take NWC_PREC_STEPS (8) steps on
      the batch; a candidate passes when every output (the loss), averaged over the last half of the steps, is within
      NWC_PREC_TOL (0.01) relative of f32's (a training that does not reproduce itself, from the device's atomics in a
      chaotic net, compares the first half, quarter, ... of the steps, the most whose two f32 runs agree within tol / 2;
      the bound is then also at least twice their deviation). The fastest passing one is kept (none: f32; a candidate must beat the best so
      far by 3%, so ties keep the earlier, more precise one), the parameters restored, the choice cached in
      <cache>/prec. NWC_PREC_VERBOSE=1 reports; NWC_PREC_FORCE=<pattern> sets the sites cyclically (tests, any backend).
   A choice is a string, one character a site in site order: f f32, b bf16, 8 fp8, 4 mx4 (a weight operand: 4 e2m1 on the
   kind::mxf4 mma when its input is mx4 (e4m3 when fp8), 8 e4m3 on the block-scaled mma when its input is MX (an mx4 one
   widened), else bf16; b bf16 mma; f f32 FMA). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "jit.h"

enum { S_ACT, S_GRAD, S_SACT, S_SGRAD, S_W };   /* stored activation / gradient, staged ones, weight operand */
static const char *const skn[5] = {"act", "grad", "sact", "sgrad", "weight"};
typedef struct {
    int kind;
    nt_node *t;       /* the OP_QUANT (the conv for a weight) */
    double err[4];    /* relative RMS error at f b 8 4 */
    char p;           /* the cheapest format within the budget */
} site;

static int lvl(char c) { return c == 'b' ? 1 : c == '8' ? 2 : c == '4' ? 3 : 0; }
static const char lvc[4] = {'f', 'b', '8', '4'};
static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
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

/* the step's sites, by id (a[4]) */
static int sites_of(site **out)
{
    size_t n;
    nt_node *const *v = nwc_step_nodes(&n);
    int ns = 0;
    for (size_t i = 0; i < n; i++)
        if ((v[i]->op == OP_QUANT || v[i]->op == OP_CONV) && v[i]->a[4] > ns) ns = (int)v[i]->a[4];
    site *s = calloc((size_t)ns + 1, sizeof *s);
    for (size_t i = 0; i < n; i++) {
        nt_node *t = v[i];
        if (t->op == OP_QUANT && t->a[4] > 0) s[t->a[4] - 1] = (site){t->a[3] == 2 ? S_SACT + (int)t->a[5] : (int)t->a[5], t, {0}, 'f'};
        else if (t->op == OP_CONV && t->a[4] > 0) s[t->a[4] - 1] = (site){S_W, t, {0}, '8'};
    }
    *out = s;
    return ns;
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

/* a site dropped (f32; a staged one at bf16, which the conv's bf16 staging does anyway): readers read its input */
static int dropped(const nt_node *t, const char *as)
{
    if (t->op != OP_QUANT || t->a[4] <= 0) return 0;
    const char c = as[t->a[4] - 1];
    return c == 'f' || (c == 'b' && t->a[3] == 2);
}
static nt_node *through(nt_node *t, const char *as)
{
    while (dropped(t, as)) t = t->in[0];
    return t;
}
/* the graph as the choice has it (u: logged, to be undone); roots rewritten in place */
static void apply(const char *as, int nr, nt_node **roots, ulog *u)
{
    size_t n;
    nt_node *const *v = nwc_step_nodes(&n);
    for (size_t i = 0; i < n; i++) {
        nt_node *t = v[i];
        for (int k = 0; k < t->nin; k++)
            if (dropped(t->in[k], as)) setp(u, &t->in[k], through(t->in[k], as));
        if (t->a[4] <= 0 || !(t->op == OP_QUANT || t->op >= OP_CONV)) continue;
        const char c = as[t->a[4] - 1];
        if (t->op == OP_QUANT && !dropped(t, as)) {
            const int f = c == 'b' ? NT_FMT_BF16 : c == '4' ? NT_FMT_MX4 : NT_FMT_MX8;
            seti(u, &t->a[0], f);
            if (f == NT_FMT_BF16) seti(u, &t->a[2], 0);
        } else if (t->op == OP_CONV || t->op == OP_CONV_BWD_DATA || t->op == OP_CONV_BWD_WEIGHT)
            seti(u, &t->a[5], c == 'b' ? NWC_W_BF16 : c == 'f' ? NWC_W_F32 : c == '8' ? NWC_W_E4M3 : NWC_W_DEF);
    }
    for (int r = 0; r < nr; r++)
        if (dropped(roots[r], as)) setp(u, &roots[r], through(roots[r], as));
}

/* ---- trials ---- */
typedef struct {
    int nr, nout;
    nt_node **roots, **targets;
    int *kinds;
    float **dst;
    int64_t *len;
    int np;            /* assigned parameters, their values at the search's start */
    nt_node **par;
    float **saved;
} trial;

static void restore(const trial *T)
{
    for (int i = 0; i < T->np; i++) {
        memcpy(nwc_param_host(T->par[i]), T->saved[i], (size_t)nwc_numel(T->par[i]) * sizeof(float));
        nwc_param_host_written(T->par[i]);
    }
}
/* a program of the graph under the choice */
static jprog *build_as(trial *T, const char *as)
{
    ulog u = {0};
    nt_node **r = malloc((size_t)T->nr * sizeof *r);
    memcpy(r, T->roots, (size_t)T->nr * sizeof *r);
    apply(as, T->nr, r, &u);
    jprog *p = nwc_jit_trial(T->nr, r, T->kinds, T->targets);
    undo(&u);
    free(r);
    return p;
}
static double time_as(trial *T, jprog *p, const char *as)
{
    ulog u = {0};
    nt_node **r = malloc((size_t)T->nr * sizeof *r);
    memcpy(r, T->roots, (size_t)T->nr * sizeof *r);
    apply(as, T->nr, r, &u);
    const double t = nwc_jit_time(p, T->nr, r);
    undo(&u);
    free(r);
    restore(T);
    return t;
}
/* K steps from the saved parameters, every output of every step into o (K x the outputs' floats) */
static void run_as(trial *T, jprog *p, const char *as, int K, float *o)
{
    ulog u = {0};
    nt_node **r = malloc((size_t)T->nr * sizeof *r);
    memcpy(r, T->roots, (size_t)T->nr * sizeof *r);
    apply(as, T->nr, r, &u);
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

static char *dupas(const char *s) { return strcpy(malloc(strlen(s) + 1), s); }

static char *search(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, site *S, int ns)
{
    const double t0 = now(), budget = envf("NWC_PREC_BUDGET", 0.2), tol = envf("NWC_PREC_TOL", 0.01);
    const int K = (int)envf("NWC_PREC_STEPS", 8), vb = verbose();
    const char *sr = getenv("NWC_ACT_SR");
    const int srn = sr && *sr && strcmp(sr, "0");
    /* the trial graph: kind 2 (nt_read) as plain outputs, every output into a buffer of its own */
    trial T = {.nr = nr};
    T.roots = malloc((size_t)nr * sizeof *T.roots), T.targets = calloc((size_t)nr, sizeof *T.targets);
    T.kinds = calloc((size_t)nr, sizeof *T.kinds), T.dst = calloc((size_t)nr, sizeof *T.dst);
    T.len = calloc((size_t)nr, sizeof *T.len), T.par = calloc((size_t)nr, sizeof *T.par), T.saved = calloc((size_t)nr, sizeof *T.saved);
    int train = 0;
    for (int i = 0; i < nr; i++) {
        T.roots[i] = roots[i], T.targets[i] = targets ? targets[i] : nullptr, T.kinds[i] = kinds[i] == 1;
        if (kinds[i] == 1) {
            train = 1;
            nt_node *p = targets[i];
            T.par[T.np] = p, T.saved[T.np] = malloc((size_t)nwc_numel(p) * sizeof(float));
            memcpy(T.saved[T.np++], nwc_param_host(p), (size_t)nwc_numel(p) * sizeof(float));
        }
    }
    /* outputs first (the A/B compares them), assignments after */
    nt_node **rr = malloc((size_t)nr * sizeof *rr), **tt = malloc((size_t)nr * sizeof *tt);
    int *kk = malloc((size_t)nr * sizeof *kk), m = 0;
    for (int pass = 0; pass < 2; pass++)
        for (int i = 0; i < nr; i++)
            if (T.kinds[i] == pass) rr[m] = T.roots[i], tt[m] = T.targets[i], kk[m++] = pass;
    memcpy(T.roots, rr, (size_t)nr * sizeof *rr), memcpy(T.targets, tt, (size_t)nr * sizeof *tt), memcpy(T.kinds, kk, (size_t)nr * sizeof *kk);
    free(rr), free(tt), free(kk);
    for (int i = 0; i < nr && T.kinds[i] == 0; i++) T.nout++, T.len[i] = nwc_numel(T.roots[i]), T.dst[i] = malloc((size_t)T.len[i] * sizeof(float));
    const int Ks = train ? K : 1;

    char *ref = malloc((size_t)ns + 1);
    for (int i = 0; i < ns; i++) ref[i] = S[i].kind == S_W ? '8' : 'f';
    ref[ns] = 0;

    /* 1. calibration: the all-f32 graph with the sites' samples (and the weight operands) as outputs */
    {
        trial C = T;
        C.roots = malloc((size_t)(nr + ns) * sizeof *C.roots), C.targets = calloc((size_t)(nr + ns), sizeof *C.targets);
        C.kinds = calloc((size_t)(nr + ns), sizeof *C.kinds), C.dst = calloc((size_t)(nr + ns), sizeof *C.dst);
        memcpy(C.roots, T.roots, (size_t)nr * sizeof *C.roots), memcpy(C.targets, T.targets, (size_t)nr * sizeof *C.targets);
        memcpy(C.kinds, T.kinds, (size_t)nr * sizeof *C.kinds), memcpy(C.dst, T.dst, (size_t)nr * sizeof *C.dst);
        ulog u = {0};
        apply(ref, nr, C.roots, &u);
        nt_node **smp = calloc((size_t)ns, sizeof *smp);
        float **sv = calloc((size_t)ns, sizeof *sv);
        for (int i = 0; i < ns; i++) {
            nt_node *x = S[i].kind == S_W ? S[i].t->in[1] : through(S[i].t->in[0], ref);
            smp[i] = S[i].kind == S_W ? x : sample(x);   /* (a weight whole: small, its blocks along axis 1) */
            if (smp[i]->op == OP_PARAM) sv[i] = nwc_param_host(smp[i]);   /* (leaves are read, not run) */
            else if (smp[i]->op == OP_INPUT && smp[i]->dt == NT_F32) sv[i] = smp[i]->raw;
            else C.roots[C.nr] = smp[i], C.dst[C.nr] = sv[i] = malloc((size_t)nwc_numel(smp[i]) * sizeof(float)), C.nr++;
        }
        jprog *p = nwc_jit_trial(C.nr, C.roots, C.kinds, C.targets);
        restore(&T);
        nwc_jit_exec(p, C.nr, C.roots, C.kinds, C.targets, C.dst);
        nwc_jit_drop(p);
        undo(&u);
        restore(&T);
        for (int i = 0; i < ns; i++) {
            const float *x = sv[i];
            site *s = &S[i];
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
        for (int i = nr; i < C.nr; i++) free(C.dst[i]);
        free(sv), free(smp), free(C.roots), free(C.targets), free(C.kinds), free(C.dst);
    }
    /* 2. candidates */
    char *head = malloc((size_t)ns + 1);
    const int nh = mark_heads(nr, roots, kinds, S, ns, head);
    enum { NC = 5 };
    char *cand[NC];
    for (int c = 0; c < NC; c++) {
        cand[c] = malloc((size_t)ns + 1), cand[c][ns] = 0;
        for (int i = 0; i < ns; i++) {
            const site *s = &S[i];
            const int g = s->kind == S_GRAD || s->kind == S_SGRAD;
            if (head[i]) { cand[c][i] = s->kind == S_W ? 'b' : 'f'; continue; }
            if (s->kind == S_W) { cand[c][i] = c == 2 ? 'b' : c < 2 && s->p == '4' ? '8' : s->p; continue; }   /* (fp4 uncapped) */
            /* caps: 0 bf16, 1 fp8, 2 fp8 with bf16 weights, 3 gradients at fp8, 4 none */
            const int cap = c == 0 ? 1 : c <= 2 ? 2 : c == 3 && g ? 2 : 3;
            const int l = lvl(s->p) < cap ? lvl(s->p) : cap;
            cand[c][i] = (s->kind == S_SACT || s->kind == S_SGRAD) && l == 1 ? 'f' : lvc[l];
        }
    }
    int64_t olen = 0;
    for (int i = 0; i < T.nout; i++) olen += T.len[i];
    /* 3. the f32 reference: timed, K steps */
    float *ro = malloc((size_t)(Ks * olen + 1) * sizeof *ro), *co = malloc((size_t)(Ks * olen + 1) * sizeof *co);
    jprog *p = build_as(&T, ref);
    const double tr = time_as(&T, p, ref);
    run_as(&T, p, ref, Ks, ro);
    run_as(&T, p, ref, Ks, co);   /* (f32 against itself: the device's own nondeterminism, atomics) */
    /* a short training that does not reproduce itself (the device's atomics, a chaotic net) compares fewer steps: the most,
       halving, whose f32 runs agree within tol / 2 (a run's first k steps are the k-step run) */
    int Ka = Ks;
    while (Ka > 1 && dev(&T, Ka, co, ro) > tol / 2) Ka /= 2;
    const double d0 = dev(&T, Ka, co, ro), lim = fmax(tol, 2 * d0);
    nwc_jit_drop(p);
    double best = tr, bdev = 0;
    char *win = dupas(ref);
    if (vb) {
        fprintf(stderr, "nwc prec: %d sites (%d at heads, kept f32), f32 %.3f ms, deviation from itself %.2e over %d of %d steps, losses", ns, nh, tr * 1e3, d0, Ka, Ks);
        for (int s = 0; s < Ks && T.nout && T.len[0] == 1; s++) fprintf(stderr, " %.5f", ro[s * olen]);
        fprintf(stderr, "\n");
    }
    for (int c = 0; c < NC; c++) {
        int dup = !strcmp(cand[c], ref);
        for (int d = 0; d < c; d++) dup |= !strcmp(cand[c], cand[d]);
        if (dup) continue;
        p = build_as(&T, cand[c]);
        const double t = time_as(&T, p, cand[c]);
        double d = -1;
        if (t < 0.97 * best) {
            run_as(&T, p, cand[c], Ks, co);
            d = dev(&T, Ka, co, ro);
            if (d <= lim) best = t, bdev = d, free(win), win = dupas(cand[c]);
        }
        nwc_jit_drop(p);
        if (vb) {
            if (d < 0) fprintf(stderr, "nwc prec: candidate %d %s %.3f ms, not 3%% faster", c, cand[c], t * 1e3);
            else fprintf(stderr, "nwc prec: candidate %d %s %.3f ms, deviation %.2e%s:", c, cand[c], t * 1e3, d, d <= lim ? "" : " (over)");
            for (int s = 0; d >= 0 && s < Ks && T.nout && T.len[0] == 1; s++) fprintf(stderr, " %.5f", co[s * olen]);
            fprintf(stderr, "\n");
        }
    }
    restore(&T);
    if (vb) {
        for (int i = 0; i < ns; i++) {
            char sh[64];
            fprintf(stderr, "nwc prec: site %d %-6s %-16s err bf16 %.4f fp8 %.4f mx4 %.4f -> %c%s\n", i + 1, skn[S[i].kind],
                    nwc_shape_str(S[i].kind == S_W ? S[i].t->in[1] : S[i].t, sh, sizeof sh), S[i].err[1], S[i].err[2], S[i].err[3], win[i], head[i] ? " (head)" : "");
        }
        int cnt[5][4] = {{0}};
        for (int i = 0; i < ns; i++) cnt[S[i].kind][lvl(win[i])]++;
        fprintf(stderr, "nwc prec: chose");
        for (int k = 0; k < 5; k++) fprintf(stderr, " %s f%d/b%d/8:%d/4:%d", skn[k], cnt[k][0], cnt[k][1], cnt[k][2], cnt[k][3]);
        fprintf(stderr, "; %.3f -> %.3f ms (x%.2f), deviation %.2e, search %.1f s\n", tr * 1e3, best * 1e3, tr / best, bdev, now() - t0);
    }
    for (int c = 0; c < NC; c++) free(cand[c]);
    free(head);
    for (int i = 0; i < T.np; i++) free(T.saved[i]);
    for (int i = 0; i < T.nout; i++) free(T.dst[i]);
    free(ro), free(co), free(ref), free(T.roots), free(T.targets), free(T.kinds), free(T.dst), free(T.len), free(T.par), free(T.saved);
    return win;
}

/* ---- per graph key ---- */
static struct { uint64_t h; char *as; } memo[64];
static int nmemo, nsearch;
static char last[4096];
void nwc_prec_reset(void)
{
    for (int i = 0; i < nmemo; i++) free(memo[i].as);
    nmemo = 0;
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
const char *nwc_prec_last(int *searches)
{
    if (searches) *searches = nsearch;
    return last;
}

static char *forced(int ns)
{
    const char *f = getenv("NWC_PREC_FORCE");
    char *as = malloc((size_t)ns + 1);
    const size_t m = strlen(f);
    for (int i = 0; i < ns; i++) as[i] = f[(size_t)i % m];
    as[ns] = 0;
    return as;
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
        char *as = forced(ns);
        apply(as, nr, r, nullptr);
        return free(as), free(S), r;
    }
    const int bk = nwc_backend();
    const char *ce = getenv("NWC_PREC_CACHE");
    const int fresh = ce && !strcmp(ce, "0");   /* (the file not read: search again, once a process) */
    char knobs[160];
    snprintf(knobs, sizeof knobs, ";prec %g %g %d %s %s %s", envf("NWC_PREC_BUDGET", 0.2), envf("NWC_PREC_TOL", 0.01), (int)envf("NWC_PREC_STEPS", 8),
             getenv("NWC_ACT_SR") ? getenv("NWC_ACT_SR") : "", getenv("NWC_GEMM") ? getenv("NWC_GEMM") : "",
             getenv("NWC_PREC_PROTECT") ? getenv("NWC_PREC_PROTECT") : "");
    const uint64_t h = fingerprint(nr, roots, kinds, targets, knobs);
    const char *as = nullptr;
    for (int i = 0; i < nmemo && !as; i++)
        if (memo[i].h == h && (int)strlen(memo[i].as) == ns) as = memo[i].as;
    if (!as) {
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
            nwc_freeze_on = fz, nsearch++;
            char tp[1400];
            if ((f = nwc_cache_wopen(path, tp, sizeof tp))) fprintf(f, "%s\n", got), nwc_cache_wclose(f, tp, path);
        }
        free(path);
        if (nmemo == 64) free(memo[--nmemo].as);
        memmove(memo + 1, memo, (size_t)nmemo * sizeof *memo);
        memo[0].h = h, memo[0].as = got, nmemo++;
        as = got;
        free(key);
    }
    snprintf(last, sizeof last, "%s", as);
    apply(as, nr, r, nullptr);
    free(S);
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
