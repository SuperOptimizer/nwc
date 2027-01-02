/* The graph: nodes, shape rules and the nt_* builders, steps and parameters. */
#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "jit.h"
#include "joint.h"

const char *const nwc_op_name[OP_COUNT] = {
    "input", "param", "const", "arange", "rand",
    "neg", "exp", "log", "sqrt", "recip", "relu", "sigmoid", "tanh", "abs", "sin", "cos", "floor", "erf", "cast", "quant",
    "add", "sub", "mul", "div", "max", "min", "lt", "eq",
    "where",
    "sum", "amax",
    "reshape", "permute", "expand", "slice", "pad", "flip", "gather", "scatter_add",
    "allreduce",
    "matmul", "conv", "conv_bwd_data", "conv_bwd_weight",
    "attn", "attn_bwd",
};

nwc_step nwc_cur;
static nt_node **step_nodes;
static size_t nstep, capstep;
static nt_node *persist;
static uint64_t next_id = 1;

jmp_buf *nwc_fail_jmp;   /* tile.c: trying a net at a size it may not take */
char nwc_fail_msg[256];
void nwc_fail(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    if (nwc_fail_jmp) {
        vsnprintf(nwc_fail_msg, sizeof nwc_fail_msg, fmt, ap);
        va_end(ap);
        longjmp(*nwc_fail_jmp, 1);
    }
    fputs("nwc: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    abort();
}

int64_t nwc_numel(const nt_node *t)
{
    int64_t n = 1;
    for (int i = 0; i < t->rank; i++) n *= t->shape[i];
    return n;
}

const char *nwc_shape_str(const nt_node *t, char *buf, size_t n)
{
    size_t o = (size_t)snprintf(buf, n, "[");
    for (int i = 0; i < t->rank && o < n; i++) o += (size_t)snprintf(buf + o, n - o, i ? ",%lld" : "%lld", (long long)t->shape[i]);
    if (o < n) snprintf(buf + o, n - o, "]");
    return buf;
}

static void *xcalloc(size_t n, size_t s)
{
    void *p = calloc(n ? n : 1, s);
    if (!p) nwc_fail("out of memory (%zu x %zu bytes)", n, s);
    return p;
}

nt_node *nwc_node(nwc_op op, nt_dtype dt, int rank, const int64_t *shape, int nin, nt_node *const *in)
{
    if (rank < 0 || rank > NT_MAXDIM) nwc_fail("%s: rank %d", nwc_op_name[op], rank);
    for (int i = 0; i < nin; i++)
        if (!in[i]) nwc_fail("%s: input %d is null", nwc_op_name[op], i);
    nt_node *t = xcalloc(1, sizeof *t);
    t->op = op, t->dt = dt, t->rank = rank, t->nin = nin, t->id = next_id++;
    for (int i = 0; i < rank; i++) {
        if (shape[i] < 0) nwc_fail("%s: negative dimension", nwc_op_name[op]);
        t->shape[i] = shape[i];
    }
    for (int i = 0; i < nin; i++) t->in[i] = in[i];
    if (op == OP_PARAM) {
        t->kind = NODE_PERSIST, t->pnext = persist, persist = t;
    } else {
        if (!nwc_cur.open) nwc_fail("%s: a tensor made outside nt_step_begin / nt_step_end", nwc_op_name[op]);
        if (nstep == capstep) {
            capstep = capstep ? 2 * capstep : 1024;
            step_nodes = realloc(step_nodes, capstep * sizeof *step_nodes);
            if (!step_nodes) nwc_fail("out of memory");
        }
        step_nodes[nstep++] = t;
    }
    return t;
}

static uint64_t qseq;   /* the stochastically rounded tensors of the step so far: their seeds, the same every step */
static int64_t psite;   /* NWC_PREC=search: the precision sites of the step so far */
/* sites a knob adds (NWC_CONV_FP8's staged conv operands) numbered after every other at the step's end (nt_step_end), so the
   others keep the numbers they have without it: a set of "#i" lines from a site dump made without the knob still names the
   same sites with it (a7da's job 535: the attention's "#i 44444" lines landed on conv activations and weights, +1 %) */
static int64_t plate;
/* a stored node made outside nwc_act_quant (grad.c stage_part's part of a concat) a precision site of its own, numbered with the
   late ones so every other site keeps its number */
void nwc_site_late(nt_node *t)
{
    if (nwc_prec_on()) t->a[4] = -++plate;
}
static nt staged_late(nt x)
{
    nt t = nwc_act_staged(x, 0);
    if (t != x && t->op == OP_QUANT && t->a[4] == psite && psite > 0) psite--, t->a[4] = -++plate;
    return t;
}
/* a GEMM site's role (0 the forward, 1 its data gradient, 2 its weight gradient) and its forward's site (grad.c), by site number;
   the NWC_PREC_SITES dump's (prec.c), so a recipe groups a layer's three GEMMs */
static int64_t *mm_tag, nmm_tag;
int64_t nwc_psite_last(void) { return psite; }
void nwc_mm_tag(int64_t site, int role, int64_t parent)
{
    if (site <= 0 || parent <= 0) return;
    if (site >= nmm_tag) {
        const int64_t n = site * 2 + 64;
        mm_tag = realloc(mm_tag, (size_t)n * sizeof *mm_tag);
        memset(mm_tag + nmm_tag, 0, (size_t)(n - nmm_tag) * sizeof *mm_tag);
        nmm_tag = n;
    }
    mm_tag[site] = parent * 4 + role;
}
int nwc_mm_role(int64_t site, int64_t *parent)
{
    const int64_t v = site > 0 && site < nmm_tag ? mm_tag[site] : 0;
    *parent = v / 4;
    return (int)(v % 4);
}

/* ---- steps ---- */
static uint64_t sr_cur;   /* (this run's step) */
static struct { uint64_t h, n; } *sr_ref;   /* (the reference's runs of each graph, by its key's hash) */
static int sr_nref;
void nwc_sr_set(uint64_t step) { sr_cur = step; }
uint64_t nwc_sr_step(void)
{
    const char *e = getenv("NWC_SR_STEP");
    return e && !strcmp(e, "0") ? 0 : sr_cur;
}
static void sr_ref_step(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets)
{
    char *key = nwc_graph_key(nr, roots, kinds, targets, BK_REF);
    uint64_t h = 1469598103934665603ull;
    for (const char *c = key; *c; c++) h = (h ^ (uint8_t)*c) * 1099511628211ull;
    free(key);
    int i = 0;
    while (i < sr_nref && sr_ref[i].h != h) i++;
    if (i == sr_nref) sr_ref = realloc(sr_ref, sizeof *sr_ref * (size_t)(sr_nref + 1)), sr_ref[sr_nref].h = h, sr_ref[sr_nref++].n = 0;
    nwc_sr_set(sr_ref[i].n++);
}
uint64_t nwc_sr_seed(uint64_t seed)
{
    const uint64_t s = nwc_sr_step();
    return seed && s ? nwc_hash(seed, s) | 1 : seed;
}
void nwc_sr_reset(void) { sr_cur = 0, sr_nref = 0; }
void nt_step_begin(void)
{
    if (nwc_cur.open) nwc_fail("nt_step_begin: a step is already open");
    nwc_cur.open = 1, qseq = 0, psite = 0, plate = 0;
    if (mm_tag) memset(mm_tag, 0, (size_t)nmm_tag * sizeof *mm_tag);
    if (nwc_prec_auto() && !getenv("NWC_GEMM")) setenv("NWC_GEMM", "bf16", 1);   /* (NWC_PREC auto: the tensor cores' formats) */
    /* (NWC_ACT bf16 / fp8 / mx4 on the GPU: the tensor cores too, unless NWC_GEMM says otherwise. Without it the convs ran f32
       FMA on operands stored in the format, the block-scaled mma never used: NWC_ACT=mx4 trained the full winding net at 7.1 s a
       step on a 5060 Ti against auto's 2.2, and the tests' mx4 mode tested f32 convs) */
    {
        const char *a = getenv("NWC_ACT");
        if (a && (!strcmp(a, "bf16") || !strcmp(a, "fp8") || !strcmp(a, "mx4")) && !getenv("NWC_GEMM") && nwc_backend() == BK_GPU) setenv("NWC_GEMM", "bf16", 1);
    }
    /* (NWC_PREC_FORCE or NWC_PREC=search without NWC_GEMM: the GPU's convs run f32 FMA, where a site's format means little and
       costs the f32 time - ift3 22 ms against 10 on a PRO 4500: warned, not set, the tests' modes being their own) */
    static int gw;
    if (!gw && nwc_prec_on() && !nwc_prec_auto() && !getenv("NWC_GEMM") && nwc_backend() == BK_GPU)
        gw = 1, fprintf(stderr, "nwc: NWC_PREC_FORCE / NWC_PREC=search without NWC_GEMM: the convs run f32; set NWC_GEMM=bf16 to time the formats\n");
    nt_sparse_end();
    nwc_ht_step_begin();
}

extern int nwc_async_req;
void nt_step_end_async(void)
{
    nwc_async_req = 1;
    nt_step_end();
    nwc_async_req = 0;
}

void nt_step_end(void)
{
    if (!nwc_cur.open) nwc_fail("nt_step_end: no step is open");
    if (plate) {   /* (the late sites after the rest: staged_late) */
        size_t n;
        nt_node *const *v = nwc_step_nodes(&n);
        for (size_t i = 0; i < n; i++)
            if (v[i]->op == OP_QUANT && v[i]->a[4] < 0) v[i]->a[4] = psite - v[i]->a[4];
        psite += plate, plate = 0;
    }
    const int nr = nwc_cur.nout + nwc_cur.nas;
    nt_node **roots = xcalloc((size_t)nr, sizeof *roots), **targets = xcalloc((size_t)nr, sizeof *targets);
    int *kinds = xcalloc((size_t)nr, sizeof *kinds);
    float **dst = xcalloc((size_t)nr, sizeof *dst);
    for (int i = 0; i < nwc_cur.nout; i++) roots[i] = nwc_cur.out[i].t, dst[i] = nwc_cur.out[i].dst;
    for (int i = 0; i < nwc_cur.nas; i++) {
        const int k = nwc_cur.nout + i;
        roots[k] = nwc_cur.as[i].v, kinds[k] = 1, targets[k] = nwc_cur.as[i].p;
    }
    int jsc = -1;
    if (nr && nwc_joint_on()) {   /* NWC_JOINT: rewrite, precision and schedule chosen together (joint.c) */
        nt_node **r = nwc_joint_roots(nr, roots, kinds, targets, &jsc);
        free(roots), roots = r;
    } else if (nr && nwc_graphopt_mode()) {   /* NWC_GRAPHOPT: the graph rewritten (gopt.c), before the precision search */
        nt_node **r = nwc_graphopt_roots(nr, roots, kinds, targets);
        free(roots), roots = r;
        const char *dry = getenv("NWC_GRAPHOPT_DRY");   /* (measurement: the report, then exit) */
        if (dry && *dry && strcmp(dry, "0")) fprintf(stderr, "%s\n", nwc_graphopt_last(nullptr)), fflush(stderr), _exit(0);
    }
    if (nr && nwc_prec_on() && !nwc_joint_on()) {   /* NWC_PREC: each site's format set (prec.c) */
        nt_node **r = nwc_prec_roots(nr, roots, kinds, targets);
        free(roots), roots = r;
    }
    /* (a rewritten output keeps the name nt_name gave it: a frozen or exported program knows its outputs by their names) */
    for (int i = 0; i < nwc_cur.nout; i++)
        if (nwc_cur.out[i].t->name && !roots[i]->name) nt_name(roots[i], nwc_cur.out[i].t->name);
    if (nr && nwc_backend() != BK_REF) nwc_sched_force = jsc, nwc_jit_run(nr, roots, kinds, targets, dst), nwc_sched_force = -1;
    else if (nr) {
        sr_ref_step(nr, roots, kinds, targets);
        nwc_ref_run(nr, roots);
        for (int i = 0; i < nwc_cur.nout; i++) {
            const nt_node *t = roots[i];
            for (int64_t j = 0, n = nwc_numel(t); j < n; j++) nwc_cur.out[i].dst[j] = (float)t->val[j];
        }
        /* every new value is computed before any parameter changes */
        for (int i = 0; i < nwc_cur.nas; i++) {
            nt_node *p = nwc_cur.as[i].p;
            memcpy(p->val, roots[nwc_cur.nout + i]->val, (size_t)nwc_numel(p) * sizeof(double));
            p->pinit = 0;
            nwc_param_round(p);   /* (stored as bf16: as the kernels' store rounds it) */
            nwc_param_dirty_val(p);
        }
    }
    free(roots), free(targets), free(kinds), free(dst);
    for (size_t i = 0; i < nstep; i++) nwc_jit_free_node(step_nodes[i]), free(step_nodes[i]->val), free(step_nodes[i]);
    nstep = 0;
    nwc_cur.nout = nwc_cur.nas = 0;
    nwc_cur.open = 0;
    nwc_host_report();
}

/* the open step's tensors freed, nothing run (tile.c: graphs built to be analysed or sized) */
void nwc_step_abort(void)
{
    for (size_t i = 0; i < nstep; i++) nwc_jit_free_node(step_nodes[i]), free(step_nodes[i]->val), free(step_nodes[i]);
    nstep = 0;
    nwc_cur.nout = nwc_cur.nas = 0;
    nwc_cur.open = 0;
}

nt_node *nwc_persist_head(void) { return persist; }
nt_node *const *nwc_step_nodes(size_t *n) { return *n = nstep, step_nodes; }

void nt_free_all(void)
{
    if (nwc_cur.open) nt_step_end();
    for (nt_node *p = persist, *q; p; p = q) q = p->pnext, nwc_jit_free_node(p), free(p->val), free((char *)p->name), free(p);
    persist = nullptr, next_id = 1;   /* (no node left: the same program builds the same graph keys again, caches hit) */
    nwc_jit_reset(), nwc_prec_reset(), nwc_graphopt_reset(), nwc_joint_reset();
    free(step_nodes), step_nodes = nullptr, capstep = 0;
    free(nwc_cur.out), free(nwc_cur.as);
    memset(&nwc_cur, 0, sizeof nwc_cur);
}

/* ---- leaves ---- */
nt nt_input(nt_dtype dt, int rank, const int64_t *shape, const void *data)
{
    nt_node *t = nwc_node(OP_INPUT, dt, rank, shape, 0, nullptr);
    const size_t bytes = (size_t)nwc_numel(t) * (dt == NT_U8 ? 1 : 4);
    t->raw = nwc_raw_alloc(bytes);
    nwc_copy(t->raw, data, bytes);
    return t;
}
nt nt_input_ref(nt_dtype dt, int rank, const int64_t *shape, const void *data)
{
    nt_node *t = nwc_node(OP_INPUT, dt, rank, shape, 0, nullptr);
    t->raw = (void *)data, t->rawref = 1;
    return t;
}

static nt persist_node(const char *name, nt_dtype dt, int rank, const int64_t *shape, int trainable)
{
    nt_node *t = nwc_node(OP_PARAM, dt, rank, shape, 0, nullptr);
    t->trainable = trainable;
    t->name = strdup(name ? name : "");
    t->val = xcalloc((size_t)nwc_numel(t), sizeof(double));
    t->fresh = NWC_F_VAL;
    return t;
}
nt nt_param(const char *name, int rank, const int64_t *shape) { return persist_node(name, NT_F32, rank, shape, 1); }
nt nt_state(const char *name, int rank, const int64_t *shape) { return persist_node(name, NT_F32, rank, shape, 0); }
nt nt_state_dt(const char *name, nt_dtype dt, int rank, const int64_t *shape)
{
    if (dt != NT_F32 && dt != NT_U8) nwc_fail("nt_state_dt %s: f32 or u8", name ? name : "");
    return persist_node(name, dt, rank, shape, 0);
}

void nt_param_set(nt p, const float *data)
{
    if (p->op != OP_PARAM) nwc_fail("nt_param_set: not a parameter");
    const size_t b = p->pbf ? (size_t)nwc_numel(p) * sizeof(float) : nwc_param_bytes(p);   /* (bf16: floats, made bf16 by the take) */
    float *h = malloc(b ? b : 4);
    if (!h) nwc_fail("out of memory");
    if (p->dt == NT_U8)   /* (a byte state: the values rounded, clamped to 0..255) */
        for (int64_t i = 0, n = nwc_numel(p); i < n; i++) ((uint8_t *)h)[i] = (uint8_t)fmin(255, fmax(0, nearbyint(data[i])));
    else memcpy(h, data, b);
    nwc_param_take(p, h);   /* (floats: the double value made from them when read) */
}
void nwc_param_round(nt_node *p)
{
    if (p->pbf)
        for (int64_t i = 0, n = nwc_numel(p); i < n; i++) p->val[i] = nwc_bf2f(nwc_f2bf((float)p->val[i]));
}
void nt_param_bf16(nt p)
{
    if (p->op != OP_PARAM) nwc_fail("nt_param_bf16: not a parameter");
    if (p->pbf) return;
    if (p->dt != NT_F32) nwc_fail("nt_param_bf16 %s: not f32", p->name ? p->name : "");
    if (p->rep) nwc_fail("nt_param_bf16 %s: already replicated (data parallel): mark it before the first step", p->name ? p->name : "");
    nwc_param_fill(p), nwc_sync_val(p);   /* (its value as it is, then the copies dropped: made again in bf16 when read) */
    nwc_jit_free_node(p);
    p->pbf = 1;
    nwc_param_round(p);
    nwc_param_dirty_val(p);
}
int nt_param_is_bf16(nt p) { return p->op == OP_PARAM && p->pbf; }
void nt_param_get(nt p, float *data)
{
    if (p->op != OP_PARAM) nwc_fail("nt_param_get: not a parameter");
    nwc_param_fill(p);
    nwc_sync_val(p);
    for (int64_t i = 0, n = nwc_numel(p); i < n; i++) data[i] = (float)p->val[i];
}

nt nt_const(double v)
{
    nt_node *t = nwc_node(OP_CONST, NT_F32, 0, nullptr, 0, nullptr);
    t->c = v;
    return t;
}
nt nt_full(nt_dtype dt, int rank, const int64_t *shape, double v)
{
    nt_node *t = nwc_node(OP_CONST, dt, 0, nullptr, 0, nullptr);
    t->c = v;
    return nt_expand(t, rank, shape);
}
nt nt_arange(int64_t n) { return nwc_node(OP_ARANGE, NT_I32, 1, &n, 0, nullptr); }
nt nt_rand(int rank, const int64_t *shape, uint64_t seed)
{
    nt_node *t = nwc_node(OP_RAND, NT_F32, rank, shape, 0, nullptr);
    t->a[0] = (int64_t)seed;
    return t;
}

/* host initialisers: counter-based, so the values do not depend on the order parameters are made in */
static double unif(uint64_t seed, uint64_t i) { return (double)(nwc_hash(seed, i) >> 11) * 0x1p-53; }
/* An initialisation is made when the value is first read (nwc_param_fill: the upload, nt_param_get, the reference), not here:
   a checkpoint loaded over it (nt_param_set) makes it moot - winding's 125M parameters drew 1.4 s of normals on 32 cores at every
   start, all overwritten by the checkpoint */
void nt_init_uniform(nt p, double lo, double hi, uint64_t seed)
{
    p->pinit = 2, p->pin_a = lo, p->pin_b = hi, p->pin_seed = seed;
    nwc_param_dirty_val(p);
}
/* (each value its own counters: the same values whatever the split; across the cores, a 142M-parameter net's init was
   2.4 s of every run's wall on one) */
struct init_normal { double *val, std; uint64_t seed; };
static void init_normal_range(void *c, int64_t lo, int64_t hi)
{
    const struct init_normal *a = c;
    for (int64_t i = lo; i < hi; i++) {
        const double u1 = 1.0 - unif(a->seed, 2 * (uint64_t)i), u2 = unif(a->seed, 2 * (uint64_t)i + 1);
        a->val[i] = a->std * sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
    }
}
void nt_init_normal(nt p, double std, uint64_t seed)
{
    p->pinit = 1, p->pin_a = std, p->pin_seed = seed;
    nwc_param_dirty_val(p);
}
void nwc_param_fill(nt_node *p)
{
    if (!p->pinit) return;
    if (p->pinit == 1) {
        struct init_normal a = {p->val, p->pin_a, p->pin_seed};
        nwc_pfor(nwc_numel(p), 1 << 16, init_normal_range, &a);
    } else
        for (int64_t i = 0, n = nwc_numel(p); i < n; i++) p->val[i] = p->pin_a + (p->pin_b - p->pin_a) * unif(p->pin_seed, (uint64_t)i);
    p->pinit = 0;
    nwc_param_round(p);
}
void nwc_param_fill_all(void)
{
    for (nt_node *p = persist; p; p = p->pnext) nwc_param_fill(p);
}
void nt_init_he(nt p, int64_t fan_in, uint64_t seed) { nt_init_normal(p, sqrt(2.0 / (double)fan_in), seed); }

/* ---- reading ---- */
int nt_rank(nt t) { return t->rank; }
int64_t nt_dim(nt t, int axis)
{
    if (axis < 0) axis += t->rank;
    if (axis < 0 || axis >= t->rank) nwc_fail("nt_dim: axis %d of a rank %d tensor", axis, t->rank);
    return t->shape[axis];
}
int64_t nt_numel(nt t) { return nwc_numel(t); }
nt_dtype nt_type(nt t) { return t->dt; }

void nt_out(nt t, float *dst)
{
    if (nwc_cur.nout == nwc_cur.capout) {
        nwc_cur.capout = nwc_cur.capout ? 2 * nwc_cur.capout : 16;
        nwc_cur.out = realloc(nwc_cur.out, (size_t)nwc_cur.capout * sizeof *nwc_cur.out);
        if (!nwc_cur.out) nwc_fail("out of memory");
    }
    nwc_cur.out[nwc_cur.nout++] = (nwc_out){t, dst};
}
void nwc_rawdst_add(const void *p, size_t n);
void nwc_rawdst_del(const void *p);
void nt_out_u8(nt t, uint8_t *dst)
{
    if (t->dt != NT_U8) nwc_fail("nt_out_u8: not a U8 tensor");
    if (nwc_backend() == BK_REF) nwc_fail("nt_out_u8: not on the reference backend");
    nwc_rawdst_add(dst, (size_t)nwc_numel(t));
    nt_out(t, (float *)(void *)dst);
}
void nt_out_u8_done(uint8_t *dst) { nwc_rawdst_del(dst); }
void nt_read(nt t, float *dst)
{
    if (nwc_backend() == BK_REF) {
        nwc_ref_run(1, &t);
        for (int64_t i = 0, n = nwc_numel(t); i < n; i++) dst[i] = (float)t->val[i];
        return;
    }
    if (t->op == OP_PARAM) { nt_param_get(t, dst); return; }
    int kind = 2;
    float *d = dst;
    void *u = nwc_prec_on() ? nwc_prec_plain(1, &t) : nullptr;   /* (NWC_PREC: a graph break runs in f32) */
    if (t->op == OP_INPUT || t->xbuf) kind = 0;   /* already a buffer: copy it out */
    nwc_jit_run(1, &t, &kind, nullptr, &d);
    if (kind == 2) {   /* realised into t->xbuf: copy that out */
        int k0 = 0;
        nwc_jit_run(1, &t, &k0, nullptr, &d);
    }
    if (u) nwc_prec_undo(u);
}
double nt_item(nt t)
{
    if (nwc_numel(t) != 1) nwc_fail("nt_item: %lld elements", (long long)nwc_numel(t));
    if (nwc_backend() == BK_REF) {
        nwc_ref_run(1, &t);
        return t->val[0];
    }
    float v;
    nt_read(t, &v);
    return v;
}

void nt_assign(nt p, nt v)
{
    if (p->op != OP_PARAM) nwc_fail("nt_assign: the target is not a parameter or state");
    if (p->rank != v->rank || memcmp(p->shape, v->shape, sizeof(int64_t) * (size_t)p->rank)) {
        char b1[128], b2[128];
        nwc_fail("nt_assign %s: shape %s from %s", p->name, nwc_shape_str(p, b1, sizeof b1), nwc_shape_str(v, b2, sizeof b2));
    }
    if (v->dt != p->dt) v = nt_cast(v, p->dt);
    for (int i = 0; i < nwc_cur.nas; i++)
        if (nwc_cur.as[i].p == p) nwc_fail("nt_assign: %s assigned twice in one step", p->name);
    if (nwc_cur.nas == nwc_cur.capas) {
        nwc_cur.capas = nwc_cur.capas ? 2 * nwc_cur.capas : 16;
        nwc_cur.as = realloc(nwc_cur.as, (size_t)nwc_cur.capas * sizeof *nwc_cur.as);
        if (!nwc_cur.as) nwc_fail("out of memory");
    }
    nwc_cur.as[nwc_cur.nas++] = (nwc_assign){p, v};
}

/* ---- elementwise ---- */
static nt unary(nwc_op op, nt x)
{
    nt_dtype dt = x->dt;
    if (op != OP_NEG && op != OP_ABS && op != OP_RELU) {
        if (dt != NT_F32) x = nt_cast(x, NT_F32);
        dt = NT_F32;
    }
    return nwc_node(op, dt, x->rank, x->shape, 1, &x);
}
nt nt_neg(nt x) { return unary(OP_NEG, x); }
nt nt_exp(nt x) { return unary(OP_EXP, x); }
nt nt_log(nt x) { return unary(OP_LOG, x); }
nt nt_sqrt(nt x) { return unary(OP_SQRT, x); }
nt nt_recip(nt x) { return unary(OP_RECIP, x); }
nt nt_relu(nt x) { return unary(OP_RELU, x); }
nt nt_sigmoid(nt x) { return unary(OP_SIGMOID, x); }
nt nt_tanh(nt x) { return unary(OP_TANH, x); }
nt nt_abs(nt x) { return unary(OP_ABS, x); }
nt nt_sin(nt x) { return unary(OP_SIN, x); }
nt nt_cos(nt x) { return unary(OP_COS, x); }
nt nt_floor(nt x) { return unary(OP_FLOOR, x); }
nt nt_erf(nt x) { return unary(OP_ERF, x); }
nt nt_rsqrt(nt x) { return nt_recip(nt_sqrt(x)); }
nt nt_square(nt x) { return nt_mul(x, x); }
nt nt_silu(nt x) { return nt_mul(x, nt_sigmoid(x)); }
nt nt_gelu(nt x)   /* the tanh form */
{
    nt u = nt_muls(nt_add(x, nt_muls(nt_mul(x, nt_square(x)), 0.044715)), 0.7978845608028654);
    return nt_mul(nt_muls(x, 0.5), nt_adds(nt_tanh(u), 1.0));
}

nt nt_gelu_erf(nt x) { return nt_mul(nt_muls(x, 0.5), nt_adds(nt_erf(nt_muls(x, 0.7071067811865476)), 1.0)); }

nt nt_cast(nt x, nt_dtype dt)
{
    if (x->dt == dt) return x;
    nt_node *t = nwc_node(OP_CAST, dt, x->rank, x->shape, 1, &x);
    return t;
}
/* a cast to its own type marked a[0] 1: the values pass, the gradient stops (grad.c). One per step tensor: each call made a
   node of its own, and a tensor detached again for each of its uses was materialised once for each (winding's embedding, a
   gather's source in each of 3 decode passes: 3 x 4.7 ms at 192^3). (A parameter's lives across steps: not kept) */
nt nt_detach(nt x)
{
    if (x->kind != NODE_PERSIST && x->det) return x->det;
    nt_node *t = nwc_node(OP_CAST, x->dt, x->rank, x->shape, 1, &x);
    t->a[0] = 1;
    if (x->kind != NODE_PERSIST) x->det = t;
    return t;
}
nt nt_quant(nt x, nt_fmt f)
{
    if (x->dt != NT_F32) x = nt_cast(x, NT_F32);
    if (f == NT_FMT_MX4 && (x->rank == 0 || x->shape[x->rank - 1] % 32))
        nwc_fail("nt_quant mx4: the last axis must be a multiple of 32");
    if (f == NT_FMT_MX8) nwc_fail("nt_quant: NT_FMT_MX8 is a storage format (NWC_ACT=fp8)");
    nt_node *t = nwc_node(OP_QUANT, NT_F32, x->rank, x->shape, 1, &x);
    t->a[0] = f;
    return t;
}

nt nwc_quant_store(nt x, int f, uint64_t seed)
{
    if (x->rank < 3) nwc_fail("a stored format needs [N][C][spatial...], not rank %d", x->rank);
    if (x->dt != NT_F32) x = nt_cast(x, NT_F32);
    nt_node *t = nwc_node(OP_QUANT, NT_F32, x->rank, x->shape, 1, &x);
    t->a[0] = f, t->a[1] = 2, t->a[2] = (int64_t)seed;
    return t;
}
static int dim_p(void)
{
    const char *d = getenv("NWC_JOINT_DIMS");
    return !d || !*d || strchr(d, 'p');
}
/* NWC_PREC: search, auto (each site's format from prec.c's table of calibrated nets, else its rules), f32 / off (none: NWC_ACT,
   NWC_GEMM as they say). Unset: auto on the GPU (auto runs NWC_GEMM=bf16), else f32. NWC_ACT set, or NWC_GEMM f32 / tf32, is
   never auto */
int nwc_prec_auto(void)
{
    const char *e = getenv("NWC_PREC"), *a = getenv("NWC_ACT"), *g = getenv("NWC_GEMM"), *f = getenv("NWC_PREC_FORCE");
    if ((f && *f) || nwc_joint_on() || (a && *a) || (g && *g && strcmp(g, "bf16"))) return 0;   /* (NWC_ACT, NWC_GEMM f32 / tf32 set: theirs) */
    if (e && *e) {
        if (!strcmp(e, "auto")) return nwc_backend() != BK_REF;
        if (!strcmp(e, "search") && (nwc_joint_gaveup() || nwc_prec_nofit())) return nwc_backend() != BK_REF;   /* (no room for the search's f32 programs) */
        if (strcmp(e, "search") && strcmp(e, "off") && strcmp(e, "f32")) nwc_fail("NWC_PREC=%s: auto, search, f32 or off", e);
        return 0;
    }
    return nwc_backend() == BK_GPU;
}
/* NWC_PREC=search or auto on a compiled backend (or NWC_PREC_FORCE, any), or NWC_JOINT: every place NWC_ACT would store a tensor
   is a site */
int nwc_prec_on(void)
{
    const char *e = getenv("NWC_PREC"), *f = getenv("NWC_PREC_FORCE");
    if (f && *f) return 1;
    if (nwc_joint_on()) return dim_p();   /* (the joint search's sites) */
    if (nwc_prec_auto()) return 1;
    /* (NWC_PREC=auto that NWC_ACT or an f32 / tf32 NWC_GEMM overrides: no sites. It searched: sparse_tile2's block-sparse part
       sets NWC_GEMM=f32 under mode:auto, and each probe of nt_infer_volume's field analysis ran a precision search, whose fp8 /
       mx4 candidates at a probe's sizes did not build on the B300: "the net does not build at any probe size") */
    if (!e || !*e || !strcmp(e, "off") || !strcmp(e, "f32") || !strcmp(e, "auto")) return 0;
    return nwc_backend() != BK_REF;
}
int nwc_act_hold;
nt nwc_act_quant(nt x, int grad)
{
    const char *e = getenv("NWC_ACT"), *sr = getenv("NWC_ACT_SR");
    if (nwc_act_hold) return x;
    if (nwc_prec_on()) {   /* a site: fp8 until prec.c sets its format at the step's end */
        nt t = nwc_quant_store(x, NT_FMT_MX8, grad && sr && strcmp(sr, "0") ? nwc_hash(0x5eed5eedull, qseq++) | 1 : 0);
        t->a[3] = grad, t->a[4] = ++psite, t->a[5] = grad;
        return t;
    }
    if (!e || !*e || !strcmp(e, "f32")) return x;
    int f = !strcmp(e, "bf16") ? NT_FMT_BF16 : !strcmp(e, "fp8") ? NT_FMT_MX8 : !strcmp(e, "mx4") ? NT_FMT_MX4 : -1;
    if (f < 0) nwc_fail("NWC_ACT=%s: f32, bf16, fp8 or mx4", e);
    /* fewer than 4 channels - a net's input volume - are bf16: a block is 32 channels under one scale byte, so one channel in e4m3 takes
       bf16's two bytes and keeps 3 bits of its mantissa. It was the largest single error of max's ink net in fp8: that input alone moved p by
       .0145 and the gradient's cosine to .994; all else in fp8, .0114 and .996 to .998 (with it .0227, .972). NWC_ACT_FEW=0: as before */
    const char *few = getenv("NWC_ACT_FEW");
    if (f != NT_FMT_BF16 && x->rank >= 3 && x->shape[1] < 4 && !(few && !strcmp(few, "0"))) f = NT_FMT_BF16;
    const uint64_t seed = grad && f != NT_FMT_BF16 && sr && strcmp(sr, "0") ? nwc_hash(0x5eed5eedull, qseq++) | 1 : 0;
    nt t = nwc_quant_store(x, f, seed);
    t->a[3] = grad;
    return t;
}

double nwc_act_eps(void)
{
    const char *e = getenv("NWC_ACT");
    if (nwc_prec_on() || (e && !strcmp(e, "fp8"))) return 0x1p-4;
    return !e ? 0 : !strcmp(e, "bf16") ? 0x1p-8 : !strcmp(e, "mx4") ? 0x1p-2 : 0;
}

/* the GPU GEMM's operand rounding unit (tests' tolerances in a mode): bf16 2^-8, tf32 2^-11, f32 0; NWC_PREC auto runs bf16 */
double nwc_gemm_eps(void)
{
    if (nwc_backend() != BK_GPU) return 0;
    const char *g = getenv("NWC_GEMM");
    if (!g || !*g) return nwc_prec_auto() ? 0x1p-8 : 0;
    return !strcmp(g, "bf16") ? 0x1p-8 : !strcmp(g, "tf32") ? 0x1p-11 : 0;
}

/* NWC_ACT's placement: at the producers (default) or NWC_ACT_AT=in at every conv operand (each one stored by a kernel of its own) */
int nwc_act_out(void)
{
    const char *a = getenv("NWC_ACT"), *e = getenv("NWC_ACT_AT");
    if (nwc_act_hold) return 0;
    if (nwc_prec_on()) return 1;
    return a && *a && strcmp(a, "f32") && !(e && !strcmp(e, "in"));
}
static int64_t base_numel(const nt_node *t)   /* through movement ops (a broadcast bias) */
{
    while (t->op >= OP_RESHAPE && t->op <= OP_FLIP && t->nin == 1) t = t->in[0];
    return nwc_numel(t);
}
/* a concat (nt_concat's sum of zero pads) of conv outputs: each stored by its conv, the concat of the stored (mega2's per-slab
   down conv, lib/mega2.c enc0_slab: its slabs' outputs were held f32 for the group norm's backward); null if a term is not a
   conv's output */
static nt store_cat(nt c, int d)
{
    if (d > 300) return nullptr;
    if (c->op == OP_PAD && c->in[0]->op == OP_CONV && c->in[0]->rank == 5) return nt_pad(nwc_act_quant(c->in[0], 0), c->a, c->b);
    if (c->op != OP_ADD || c->nin != 2 || c->in[1]->op != OP_PAD) return nullptr;
    nt a = store_cat(c->in[0], d + 1), b = a ? store_cat(c->in[1], d + 1) : nullptr;
    return b ? nt_add(a, b) : nullptr;
}
nt nwc_act_store_out(nt y)
{
    if (!nwc_act_out() || y->rank != 5) return y;
    if (y->op == OP_CONV) return nwc_act_quant(y, 0);
    nt sc = store_cat(y, 0);
    if (sc) return sc;
    for (int k = 0; y->op == OP_ADD && k < 2; k++)   /* (a concat of convs plus a broadcast bias) */
        if (base_numel(y->in[1 - k]) * 8 < nwc_numel(y) && (sc = store_cat(y->in[k], 0))) return nt_add(sc, y->in[1 - k]);
    /* a conv plus a broadcast bias: the conv's output stored, the bias added where it is read */
    for (int k = 0; y->op == OP_ADD && k < 2; k++)
        if (y->in[k]->op == OP_CONV && y->in[k]->rank == 5 && base_numel(y->in[1 - k]) * 8 < nwc_numel(y))
            return nt_add(nwc_act_quant(y->in[k], 0), y->in[1 - k]);
    return y;
}
/* NWC_TOK_SITES=1: a token tensor [...][C] (C a multiple of 32: a transformer's GEMM output, its activations) a site, stored in
   blocks of 32 along C (as prec.c qa_wrap stores a GEMM's A: the [M][C] rows viewed [1][C][M], the stored axis the channels).
   Numbered after every other site (staged_late), so the sites without it keep their numbers (auto's table keys); off by
   default for the same reason */
nt nt_act_store(nt y)
{
    const char *e = getenv("NWC_TOK_SITES");
    const int R = y->rank;
    if (!e || strcmp(e, "1") || !nwc_act_out() || R < 2 || y->shape[R - 1] % 32 || nwc_numel(y) < 1 << 16 || nwc_is_stored(y)) return y;
    const int64_t C = y->shape[R - 1], M = nwc_numel(y) / C;
    nt x = nt_reshape(nt_transpose(nt_reshape(y, 2, (int64_t[]){M, C}), 0, 1), 3, (int64_t[]){1, C, M});
    nt q = nwc_act_quant(x, 0);
    if (q != x && q->op == OP_QUANT && q->a[4] == psite && psite > 0) psite--, q->a[4] = -++plate;
    return q == x ? y : nt_reshape(nt_transpose(nt_reshape(q, 2, (int64_t[]){C, M}), 0, 1), R, y->shape);
}
/* (the row-major order viewed [1][32][M], its 32 consecutive elements a stored block along the channels: the cl layout's element
   (c, m) at m 32 + c, the order itself - views either side, read through by the store and its readers) */
nt nt_store_rows(nt y, int fmt, uint64_t seed)
{
    const int R = y->rank;
    if (fmt < 0 || R < 1 || y->shape[R - 1] % 32 || y->dt != NT_F32 || nwc_is_stored(y)) return y;
    const int64_t M = nwc_numel(y) / 32;
    nt x = nt_reshape(nt_transpose(nt_reshape(y, 2, (int64_t[]){M, 32}), 0, 1), 3, (int64_t[]){1, 32, M});
    nt q = nwc_quant_store(x, fmt, seed);
    q->a[3] = 0;
    return nt_reshape(nt_transpose(nt_reshape(q, 2, (int64_t[]){32, M}), 0, 1), R, y->shape);
}
/* x computed elementwise and through movement ops from stored tensors (at least one of role grad), nothing else of a
   comparable size (small operands: statistics, parameters); budget bounds the walk */
static int fed_walk(const nt_node *t, int64_t big, int grad, int *seen, int *budget)
{
    if (--*budget < 0) return 0;
    if (t->op == OP_QUANT && t->a[1] && t->a[3] != 2) {   /* (a staged one, nwc_act_staged, is the expression it rounds) */
        if (t->a[3] == grad) *seen = 1;
        return 1;
    }
    if (nwc_numel(t) * 8 < big) return 1;
    if (!((t->op >= OP_NEG && t->op <= OP_WHERE) || (t->op >= OP_RESHAPE && t->op <= OP_FLIP))) return 0;
    for (int k = 0; k < t->nin; k++)
        if (!fed_walk(t->in[k], big, grad, seen, budget)) return 0;
    return 1;
}
/* NWC_CONV_FP8=1: a direct conv's stored operand (bf16, say) gets a staged site too, so the conv computes on the block-scaled mma
   at that site's format while the tensor stays stored as its own site says (fp8 compute, bf16 storage); the weight gradient at
   a weight site of 8 runs e4m3 whatever its input's storage (prec.c). New sites: off by default (auto's table keys) */
int nwc_conv_fp8(void)
{
    const char *e = getenv("NWC_CONV_FP8");   /* (read each call: prec_late_sites runs with and without it) */
    return e && !strcmp(e, "1");
}
int nwc_is_stored(const nt_node *x) { return x->op == OP_QUANT && x->a[1] && x->a[3] != 2; }
nt nwc_act_staged(nt x, int grad)
{
    const char *e = getenv("NWC_ACT");
    if (nwc_act_hold || (!nwc_prec_on() && (!e || (strcmp(e, "fp8") && strcmp(e, "mx4"))))) return x;
    nt t = nwc_act_quant(x, grad);
    t->a[3] = 2;
    return t;
}
/* the reads of stored tensors (comparable in size to x) an expression staged into its consumer makes, per output value, counted
   along every path (a 2x linear upsample, lib/ops.c up2, reads its input twice an axis: 8 for a 3D one) */
static int reads_walk(const nt_node *t, int64_t big, int *budget)
{
    if (--*budget < 0) return 1 << 20;
    if (nwc_numel(t) * 64 < big || t->op == OP_INPUT || t->op == OP_PARAM || t->op == OP_CONST) return 0;   /* (statistics, weights; an
                                                                                                    upsample's input is 1/8 of it) */
    if (nwc_is_stored(t)) return 1;
    if (!((t->op >= OP_NEG && t->op <= OP_WHERE) || (t->op >= OP_RESHAPE && t->op <= OP_FLIP))) return 1;
    int n = 0;
    for (int k = 0; k < t->nin && n < 1 << 20; k++) n += reads_walk(t->in[k], big, budget);
    return n;
}
int nwc_stage_reads(const nt_node *x)
{
    int budget = 4096;
    return reads_walk(x, nwc_numel(x), &budget);
}
/* a bf16 direct weight gradient (t) of 16 input channels and more whose g is an expression of two maps or more of its size, none
   of them its own: the block of every 16 input channels evaluates it again, a value a load. Stored once as bf16, the rounding the
   mma applies anyway, it is read 8 channels a load. The cube net's 32 -> 32 at 96^3 n2 on an RTX
   3090: 4.8 -> 2.5 ms, the store .76. NWC_WG_GSTORE=1: only where g is made of stored formats, 0: never. Nor (unless it is 2) where
   NWC_STORE_BF16 stores the maps of g's size in bf16 already: they are read 8 channels a load as they are, and the copy is a map more at the
   step's peak (wind96's step at 384^3 on an RTX 5080, medians: 293 ms without, 285 with, 264 and 269 on the card's own clock; 6.4 GB at 1024^3). With 8 to 16
   input channels one block reads all of x, and g is staged once, but f32 maps are then read a value a load, the norm's and the activation's backward
   worked out for the 32 rows of the block whatever the output channels: stored too, unless every map g is made of has a stored format already (a loss
   of up to 1 % of a step), and under NWC_STORE_BF16 above 16 output channels (8 x 24 at 256^3 on an RTX 5090: 7.4 -> 1.7 ms, the store beside it; 12 x
   12 loses there: a 2D ink net's step 113 -> 116 ms) */
int nwc_wg_gexpr_n;   /* (how often: tests) */
int nwc_wg_gexpr(const nt_node *t)
{
    const char *e = getenv("NWC_WG_GSTORE");
    if ((e && (!strcmp(e, "0") || !strcmp(e, "1"))) || t->op != OP_CONV_BWD_WEIGHT || nwc_backend() != BK_GPU || nwc_gemm_eps() < 0x1p-8 || t->a[5] == NWC_W_F32 || t->a[6]) return 0;
    const nt_node *x = t->in[0], *g = t->in[1];
    if (x->rank != 5) return 0;
    const int few = x->shape[1] <= 16;
    const char *sb = e || (few && g->shape[1] > 16) ? nullptr : getenv("NWC_STORE_BF16");
    if (sb && atof(sb) > 0 && (double)nwc_numel(g) * 4 >= atof(sb) * 1e6) return 0;
    if (x->shape[1] < 8 || t->cv[10] != 3 || t->cv[9] != 1 || t->shape[2] * t->shape[3] * t->shape[4] < 9 || nwc_numel(g) < 1 << 23) return 0;
    for (int i = 0; i < 3; i++)
        if (t->cv[i] != 1 || t->cv[6 + i] != 1 || t->shape[2 + i] > 3) return 0;
    if (!((g->op >= OP_NEG && g->op <= OP_WHERE) || (g->op >= OP_RESHAPE && g->op <= OP_FLIP))) return 0;   /* (a kernel's own output) */
    if (nwc_stage_reads(g) < 2) return 0;
    int seen = 0, budget = 4096;
    if (few && fed_walk(g, nwc_numel(g), 1, &seen, &budget)) return 0;   /* (every map it reads has a stored format) */
    nwc_wg_gexpr_n++;
    return 1;
}
/* the same weight gradient's x: an expression (a norm's x^, scaled and shifted, through the activation) is worked out again for every block of 32
   output channels, 2.3 times a voxel each with the blocks' halos. Above 32 of them it is stored once in bf16 too, just before: a 27 M diffusion
   U-Net's step (8 x 24 x 256^2, NWC_STORE_BF16=16) on an RTX 5090 149.9 -> 139.2 ms, its weight gradients 56 -> 42, the stores 4, the peak the
   same. Not with formats per site or
   NWC_ACT (the block-scaled kernels evaluate x once; dino_train lost 1 %), nor a map of over 1 GB in bf16: at a tight budget the copy is what does not
   fit, and at 1,024^3 it gained nothing. NWC_WG_XSTORE=0: never */
int nwc_wg_xexpr_n;   /* (how often: tests) */
int nwc_wg_xexpr(const nt_node *t)
{
    const char *e = getenv("NWC_WG_XSTORE");
    if ((e && !strcmp(e, "0")) || nwc_act_out() || t->op != OP_CONV_BWD_WEIGHT || nwc_backend() != BK_GPU || nwc_gemm_eps() < 0x1p-8 || t->a[5] == NWC_W_F32 || t->a[6]) return 0;
    const nt_node *x = t->in[0];
    if (x->rank != 5 || t->shape[0] <= 32 || t->cv[10] != 3 || t->cv[9] != 1 || t->shape[2] * t->shape[3] * t->shape[4] < 9 || nwc_numel(x) < 1 << 20 || nwc_numel(x) > 1 << 29) return 0;
    for (int i = 0; i < 3; i++)
        if (t->cv[i] != 1 || t->cv[6 + i] != 1 || t->shape[2 + i] > 3) return 0;
    if (!(x->op >= OP_NEG && x->op <= OP_WHERE) || nwc_stage_reads(x) < 1) return 0;   /* (a stored map, or a view of one: read as it is) */
    nwc_wg_xexpr_n++;
    return 1;
}
int nwc_stored_fed(const nt_node *x, int grad)
{
    if (!nwc_act_out()) return 0;
    int seen = 0, budget = 4096;
    return fed_walk(x, nwc_numel(x), grad, &seen, &budget) && seen;
}

static nt_dtype promote(nt_dtype a, nt_dtype b) { return a == NT_F32 || b == NT_F32 ? NT_F32 : a == NT_I32 || b == NT_I32 ? NT_I32 : NT_U8; }

/* numpy broadcasting of n tensors to one shape, in place */
static void broadcast(int n, nt *ts)
{
    int rank = 0;
    for (int i = 0; i < n; i++) rank = ts[i]->rank > rank ? ts[i]->rank : rank;
    int64_t shape[NT_MAXDIM];
    for (int d = 0; d < rank; d++) {
        int64_t s = 1;
        for (int i = 0; i < n; i++) {
            const int k = d - (rank - ts[i]->rank);
            const int64_t v = k < 0 ? 1 : ts[i]->shape[k];
            if (v != 1) {
                if (s != 1 && s != v) {
                    char b1[128], b2[128];
                    nwc_fail("cannot broadcast %s and %s", nwc_shape_str(ts[0], b1, sizeof b1), nwc_shape_str(ts[i], b2, sizeof b2));
                }
                s = v;
            }
        }
        shape[d] = s;
    }
    for (int i = 0; i < n; i++) ts[i] = nt_expand(ts[i], rank, shape);
}

static nt binary(nwc_op op, nt a, nt b)
{
    nt ts[2] = {a, b};
    broadcast(2, ts);
    nt_dtype dt = promote(a->dt, b->dt);
    if (op == OP_DIV) dt = NT_F32;
    for (int i = 0; i < 2; i++)
        if (ts[i]->dt != dt) ts[i] = nt_cast(ts[i], dt);
    return nwc_node(op, op == OP_LT || op == OP_EQ ? NT_U8 : dt, ts[0]->rank, ts[0]->shape, 2, ts);
}
nt nt_add(nt a, nt b) { return binary(OP_ADD, a, b); }
nt nt_sub(nt a, nt b) { return binary(OP_SUB, a, b); }
nt nt_mul(nt a, nt b) { return binary(OP_MUL, a, b); }
nt nt_div(nt a, nt b) { return binary(OP_DIV, a, b); }
nt nt_max(nt a, nt b) { return binary(OP_MAX, a, b); }
nt nt_min(nt a, nt b) { return binary(OP_MIN, a, b); }
nt nt_lt(nt a, nt b) { return binary(OP_LT, a, b); }
nt nt_eq(nt a, nt b) { return binary(OP_EQ, a, b); }
nt nt_gt(nt a, nt b) { return binary(OP_LT, b, a); }
static nt not01(nt m) { return binary(OP_EQ, m, nt_full(NT_U8, 0, nullptr, 0)); }
nt nt_le(nt a, nt b) { return not01(nt_lt(b, a)); }
nt nt_ge(nt a, nt b) { return not01(nt_lt(a, b)); }
nt nt_adds(nt x, double v) { return nt_add(x, nt_const(v)); }
nt nt_muls(nt x, double v) { return nt_mul(x, nt_const(v)); }
nt nt_pows(nt x, double p)
{
    if (p == 1) return x;
    if (p == 2) return nt_square(x);
    if (p == 0.5) return nt_sqrt(x);
    if (p == -1) return nt_recip(x);
    if (p == -0.5) return nt_rsqrt(x);
    return nt_exp(nt_muls(nt_log(x), p));
}
nt nt_clamp(nt x, double lo, double hi) { return nt_min(nt_max(x, nt_const(lo)), nt_const(hi)); }

nt nt_where(nt c, nt a, nt b)
{
    nt ts[3] = {c, a, b};
    broadcast(3, ts);
    const nt_dtype dt = promote(a->dt, b->dt);
    for (int i = 1; i < 3; i++)
        if (ts[i]->dt != dt) ts[i] = nt_cast(ts[i], dt);
    return nwc_node(OP_WHERE, dt, ts[0]->rank, ts[0]->shape, 3, ts);
}

/* ---- reductions ---- */
static nt drop_axes(nt t, unsigned axes)
{
    int64_t s[NT_MAXDIM];
    int r = 0;
    for (int i = 0; i < t->rank; i++)
        if (!(axes >> i & 1)) s[r++] = t->shape[i];
    return nt_reshape(t, r, s);
}
/* a sum over a concatenation's axis, a sum of each piece's: the elementwise expression it sums read through slices, each piece's
   pad conditions then constant (a select chain of every piece a value, evaluated for each, before). mega2 at P1024: its
   GroupNorm statistics, their gradient's sums and the affine's over the 16 z-slabs of a level - 5 reductions, 388 ms a step at
   19 - 68x their floor (job 1340, RTX PRO 6000); now 498 -> 169 ms in those sums, the step 12099 -> 11869 ms (job 1344, one pod). The concatenation found below the summand through elementwise, movement and
   quantising nodes (an add of 4 or more zero pads along one axis); the summed axis its axis (extent D, the planes after it P
   elements) or a flattened tail holding it (GroupNorm's [N][G][M]: viewed [..][M / (D P)][D][P]). Any cut gives the same sum:
   a mismatch costs kernels, not values. NWC_CAT_SUM=0: one sum */
static nt reduce(nwc_op op, nt x, unsigned axes, int keepdim);
static _Thread_local nt_node *cat_vis[512];
static int cat_find(nt_node *t, int d, int *seen, int64_t *cut, int *np, int64_t *D, int64_t *P)
{
    if (d > 24 || *seen >= 512 || t->op == OP_INPUT || t->op == OP_PARAM || t->op == OP_CONST || t->xbuf) return 0;
    for (int i = 0; i < *seen; i++)
        if (cat_vis[i] == t) return 0;
    cat_vis[(*seen)++] = t;
    if (t->op == OP_ADD && t->in[0]->op != OP_PAD && t->in[1]->op == OP_PAD) {   /* (nt_concat: ((p0 + p1) + p2) + ...) */
        nt_node *pc[64];
        int n = 0, ax = -1, ok = 1;
        nt_node *a = t;
        while (a->op == OP_ADD && a->in[1]->op == OP_PAD && n < 63) pc[n++] = a->in[1], a = a->in[0];
        if (a->op == OP_PAD) pc[n++] = a;
        else ok = 0;
        for (int i = 0; i < n && ok; i++)
            for (int k = 0; k < t->rank && ok; k++)
                if (pc[i]->a[k] || pc[i]->b[k]) ok = ax < 0 || ax == k, ax = k;
        if (ok && ax >= 0 && n >= 4 && n < 64) {
            int64_t c[64];
            for (int i = 0; i < n; i++) c[i] = pc[i]->a[ax];
            for (int i = 1; i < n; i++)   /* (by offset) */
                for (int j = i; j > 0 && c[j] < c[j - 1]; j--) { const int64_t u = c[j]; c[j] = c[j - 1], c[j - 1] = u; }
            int64_t pl = 1;
            for (int k = ax + 1; k < t->rank; k++) pl *= t->shape[k];
            for (int i = 0; i < n; i++) cut[i] = c[i];
            cut[n] = t->shape[ax], *np = n, *D = t->shape[ax], *P = pl;
            return 1;
        }
    }
    const int pass = (t->op >= OP_NEG && t->op <= OP_WHERE) || t->op == OP_RESHAPE || t->op == OP_EXPAND || t->op == OP_SLICE;
    if (!pass) return 0;
    for (int i = 0; i < t->nin; i++)
        if (cat_find(t->in[i], d + 1, seen, cut, np, D, P)) return 1;
    return 0;
}
static _Thread_local int cat_in;   /* (a piece's sum: not split again) */
static nt cat_sum(nt x, unsigned axes, int keepdim)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_CAT_SUM") && !strcmp(getenv("NWC_CAT_SUM"), "0"));
    if (!on || cat_in || nwc_numel(x) < (1ll << 24)) return nullptr;
    int64_t cut[65], D = 0, P = 0;
    int np = 0, seen = 0;
    const int fnd = cat_find(x, 0, &seen, cut, &np, &D, &P);
    if (!fnd) return nullptr;
    /* the axis: its extent D with P after it, or the last, a multiple of D P (a flattened tail) */
    int a = -1, flat = 0;
    for (int k = 0; k < x->rank && a < 0; k++) {
        if (!(axes >> k & 1)) continue;
        int64_t in = 1;
        for (int j = k + 1; j < x->rank; j++) in *= x->shape[j];
        if (x->shape[k] == D && in == P) a = k;
        else if (k == x->rank - 1 && x->shape[k] % (D * P) == 0 && x->rank + 2 <= NT_MAXDIM) a = k, flat = 1;
    }
    if (a < 0) return nullptr;
    nt v = x;
    unsigned ax = axes;
    int za = a;
    if (flat) {   /* [..][M] -> [..][M / (D P)][D][P] */
        int64_t s[NT_MAXDIM];
        for (int k = 0; k < x->rank - 1; k++) s[k] = x->shape[k];
        s[a] = x->shape[a] / (D * P), s[a + 1] = D, s[a + 2] = P;
        v = nt_reshape(x, x->rank + 2, s);
        ax = axes | 1u << (a + 1) | 1u << (a + 2), za = a + 1;
    }
    cat_in = 1;
    nt r = nullptr;
    for (int i = 0; i < np; i++) {
        int64_t st[NT_MAXDIM] = {0}, sp[NT_MAXDIM];
        for (int k = 0; k < v->rank; k++) sp[k] = v->shape[k];
        st[za] = cut[i], sp[za] = cut[i + 1];
        nt q = reduce(OP_SUM, nt_slice(v, st, sp), ax, 1);
        r = r ? nt_add(r, q) : q;
    }
    cat_in = 0;
    if (flat) {
        int64_t s[NT_MAXDIM];
        for (int k = 0; k < x->rank; k++) s[k] = axes >> k & 1 ? 1 : x->shape[k];
        r = nt_reshape(r, x->rank, s);
    }
    return keepdim ? r : drop_axes(r, axes);
}
static nt reduce(nwc_op op, nt x, unsigned axes, int keepdim)
{
    if (x->rank < 32) axes &= (1u << x->rank) - 1;
    if (op == OP_SUM && axes && x->dt != NT_U8) {
        nt c = cat_sum(x, axes, keepdim);
        if (c) return c;
    }
    int64_t s[NT_MAXDIM];
    for (int i = 0; i < x->rank; i++) s[i] = axes >> i & 1 ? 1 : x->shape[i];
    nt_node *t = x;
    if (axes) {
        if (op == OP_SUM && x->dt == NT_U8) x = nt_cast(x, NT_I32);
        t = nwc_node(op, x->dt, x->rank, s, 1, &x);
        t->a[0] = axes;
    }
    return keepdim ? t : drop_axes(t, axes);
}
nt nt_sum(nt x, unsigned axes, int keepdim) { return reduce(OP_SUM, x, axes, keepdim); }
nt nt_amax(nt x, unsigned axes, int keepdim) { return reduce(OP_AMAX, x, axes, keepdim); }
nt nt_mean(nt x, unsigned axes, int keepdim)
{
    int64_t n = 1;
    for (int i = 0; i < x->rank; i++)
        if (axes >> i & 1) n *= x->shape[i];
    return nt_muls(nt_sum(nt_cast(x, NT_F32), axes, keepdim), 1.0 / (double)(n ? n : 1));
}
nt nt_sum_all(nt x) { return nt_sum(x, ~0u, 0); }
nt nt_mean_all(nt x) { return nt_mean(x, ~0u, 0); }

/* ---- movement ---- */
nt nt_reshape(nt x, int rank, const int64_t *shape)
{
    int64_t s[NT_MAXDIM], n = 1;
    int neg = -1;
    if (rank > NT_MAXDIM) nwc_fail("nt_reshape: rank %d", rank);
    for (int i = 0; i < rank; i++) {
        s[i] = shape[i];
        if (s[i] == -1) {
            if (neg >= 0) nwc_fail("nt_reshape: two -1 entries");
            neg = i;
        } else n *= s[i];
    }
    if (neg >= 0) s[neg] = n ? nwc_numel(x) / n : 0, n *= s[neg];
    if (n != nwc_numel(x)) nwc_fail("nt_reshape: %lld elements into %lld", (long long)nwc_numel(x), (long long)n);
    if (rank == x->rank && !memcmp(s, x->shape, sizeof(int64_t) * (size_t)rank)) return x;
    return nwc_node(OP_RESHAPE, x->dt, rank, s, 1, &x);
}

nt nt_permute(nt x, const int *perm)
{
    int64_t s[NT_MAXDIM];
    unsigned seen = 0;
    int id = 1;
    for (int i = 0; i < x->rank; i++) {
        if (perm[i] < 0 || perm[i] >= x->rank || seen >> perm[i] & 1) nwc_fail("nt_permute: not a permutation");
        seen |= 1u << perm[i], s[i] = x->shape[perm[i]], id &= perm[i] == i;
    }
    if (id) return x;
    nt_node *t = nwc_node(OP_PERMUTE, x->dt, x->rank, s, 1, &x);
    for (int i = 0; i < x->rank; i++) t->a[i] = perm[i];
    return t;
}
nt nt_transpose(nt x, int a, int b)
{
    int p[NT_MAXDIM];
    if (a < 0) a += x->rank;
    if (b < 0) b += x->rank;
    for (int i = 0; i < x->rank; i++) p[i] = i;
    p[a] = b, p[b] = a;
    return nt_permute(x, p);
}

nt nt_expand(nt x, int rank, const int64_t *shape)
{
    if (rank < x->rank) nwc_fail("nt_expand: rank %d to %d", x->rank, rank);
    if (rank > x->rank) {   /* leading ones first */
        int64_t s[NT_MAXDIM];
        const int k = rank - x->rank;
        for (int i = 0; i < rank; i++) s[i] = i < k ? 1 : x->shape[i - k];
        x = nt_reshape(x, rank, s);
    }
    int same = 1;
    for (int i = 0; i < rank; i++) {
        if (x->shape[i] != shape[i] && x->shape[i] != 1) {
            char b[128];
            nwc_fail("nt_expand: %s to dimension %lld at axis %d", nwc_shape_str(x, b, sizeof b), (long long)shape[i], i);
        }
        same &= x->shape[i] == shape[i];
    }
    return same ? x : nwc_node(OP_EXPAND, x->dt, rank, shape, 1, &x);
}

/* a slice of a sum of zero pads (nt_concat) inside one term's unpadded box, every other term's box outside it: that term's
   input sliced (mega2's per-slab loss over the head slabs' concat, lib/mega2.c dec0_slab: the concat itself never made) */
static nt slice_cat(nt x, const int64_t *start, const int64_t *stop)
{
    nt hit = nullptr;
    int64_t at[NT_MAXDIM] = {0};
    for (nt c = x; c;) {
        nt p = c->op == OP_ADD && c->nin == 2 && c->in[1]->op == OP_PAD ? c->in[1] : c->op == OP_PAD ? c : nullptr;
        if (!p || p->dt != x->dt) return nullptr;
        int in = 1, out = 0;
        for (int i = 0; i < x->rank; i++) {
            const int64_t lo = p->a[i], hi = lo + p->in[0]->shape[i];
            if (start[i] >= lo && stop[i] <= hi) continue;
            in = 0, out |= stop[i] <= lo || start[i] >= hi;
        }
        if (in && !hit) {
            hit = p->in[0];
            for (int i = 0; i < x->rank; i++) at[i] = p->a[i];
        } else if (!out) return nullptr;
        c = c == p ? nullptr : c->in[0];
    }
    if (!hit) return nullptr;
    int64_t a[NT_MAXDIM], b[NT_MAXDIM];
    for (int i = 0; i < x->rank; i++) a[i] = start[i] - at[i], b[i] = stop[i] - at[i];
    return nt_slice(hit, a, b);
}
nt nt_slice(nt x, const int64_t *start, const int64_t *stop)
{
    int64_t s[NT_MAXDIM];
    int whole = 1;
    for (int i = 0; i < x->rank; i++) {
        if (start[i] < 0 || start[i] > stop[i] || stop[i] > x->shape[i]) nwc_fail("nt_slice: [%lld, %lld) of %lld at axis %d",
            (long long)start[i], (long long)stop[i], (long long)x->shape[i], i);
        s[i] = stop[i] - start[i], whole &= s[i] == x->shape[i];
    }
    if (whole) return x;
    nt f = slice_cat(x, start, stop);
    if (f) return f;
    nt_node *t = nwc_node(OP_SLICE, x->dt, x->rank, s, 1, &x);
    for (int i = 0; i < x->rank; i++) t->a[i] = start[i], t->b[i] = stop[i];
    return t;
}

nt nt_pad(nt x, const int64_t *lo, const int64_t *hi)
{
    int64_t s[NT_MAXDIM];
    int none = 1;
    for (int i = 0; i < x->rank; i++) {
        if (lo[i] < 0 || hi[i] < 0) nwc_fail("nt_pad: negative padding");
        s[i] = x->shape[i] + lo[i] + hi[i], none &= !lo[i] && !hi[i];
    }
    if (none) return x;
    nt_node *t = nwc_node(OP_PAD, x->dt, x->rank, s, 1, &x);
    for (int i = 0; i < x->rank; i++) t->a[i] = lo[i], t->b[i] = hi[i];
    return t;
}

/* NT_PAD_BORDER (F.pad's 'replicate'): along each padded axis the edge planes broadcast over the padding and concatenated
   with x - slices, expands and zero pads, so every backend runs it, fused, and its gradient is theirs */
nt nt_pad_mode(nt x, const int64_t *lo, const int64_t *hi, int mode)
{
    if (mode == NT_PAD_ZEROS) return nt_pad(x, lo, hi);
    if (mode != NT_PAD_BORDER) nwc_fail("nt_pad_mode: mode %d", mode);
    for (int d = 0; d < x->rank; d++) {
        if (lo[d] < 0 || hi[d] < 0) nwc_fail("nt_pad_mode: negative padding");
        if (!lo[d] && !hi[d]) continue;
        nt part[3];
        int np = 0;
        int64_t st[NT_MAXDIM] = {0}, sp[NT_MAXDIM], sh[NT_MAXDIM];
        for (int i = 0; i < x->rank; i++) sp[i] = sh[i] = x->shape[i];
        for (int e = 0; e < 2; e++) {
            const int64_t n = e ? hi[d] : lo[d];
            if (!n) continue;
            st[d] = e ? x->shape[d] - 1 : 0, sp[d] = st[d] + 1, sh[d] = n;
            nt edge = nt_expand(nt_slice(x, st, sp), x->rank, sh);
            if (!e) part[np++] = edge, part[np++] = x;
            else { if (!np) part[np++] = x; part[np++] = edge; }
        }
        x = nt_concat(np, part, d);
    }
    return x;
}

nt nt_flip(nt x, unsigned axes)
{
    if (x->rank < 32) axes &= (1u << x->rank) - 1;
    if (!axes) return x;
    nt_node *t = nwc_node(OP_FLIP, x->dt, x->rank, x->shape, 1, &x);
    t->a[0] = axes;
    return t;
}

nt nt_concat(int n, const nt *ts, int axis)
{
    if (n < 1) nwc_fail("nt_concat: no tensors");
    const int r = ts[0]->rank;
    if (axis < 0) axis += r;
    int64_t total = 0;
    for (int i = 0; i < n; i++) {
        if (ts[i]->rank != r) nwc_fail("nt_concat: ranks differ");
        for (int d = 0; d < r; d++)
            if (d != axis && ts[i]->shape[d] != ts[0]->shape[d]) nwc_fail("nt_concat: shapes differ off axis %d", axis);
        total += ts[i]->shape[axis];
    }
    nt acc = nullptr;
    int64_t off = 0;
    for (int i = 0; i < n; i++) {
        int64_t lo[NT_MAXDIM] = {0}, hi[NT_MAXDIM] = {0};
        lo[axis] = off, hi[axis] = total - off - ts[i]->shape[axis];
        off += ts[i]->shape[axis];
        nt p = nt_pad(ts[i], lo, hi);
        acc = acc ? nt_add(acc, p) : p;
    }
    return acc;
}

nt nt_gather(nt src, nt idx)
{
    if (idx->dt == NT_F32) nwc_fail("nt_gather: real indices");
    nt in[2] = {src, idx};
    return nwc_node(OP_GATHER, src->dt, idx->rank, idx->shape, 2, in);
}
/* nt_slice_dyn: a gather whose flat index is built from per-axis aranges and the offsets (I32 leaves and elementwise ops that
   lower inlines into the reading kernel: no index tensor, the offsets one load). Marked a[0] = 1 with the offsets in in[2]
   (not an operand: nin stays 2) for grad.c, whose gradient of it is nwc_slice_dyn_grad, not the scatter of a general gather. */
static nt icon(int64_t v) { return nt_full(NT_I32, 0, nullptr, (double)v); }
static nt dyn_coord(int rank, int d, int64_t n, nt off, int sign)   /* [1..n..1] I32: i + sign off[d] */
{
    int64_t s[NT_MAXDIM], one[NT_MAXDIM];
    for (int i = 0; i < rank; i++) s[i] = i == d ? n : 1, one[i] = 1;
    nt a = nt_reshape(nt_arange(n), rank, s), o = nt_reshape(nt_slice(off, (int64_t[]){d}, (int64_t[]){d + 1}), rank, one);
    return sign > 0 ? nt_add(a, o) : nt_sub(a, o);
}
nt nt_slice_dyn(nt x, nt off, const int64_t *shape)
{
    const int r = x->rank;
    if (off->dt != NT_I32 || off->rank != 1 || off->shape[0] != r) nwc_fail("nt_slice_dyn: the offsets must be I32 [%d]", r);
    for (int d = 0; d < r; d++)
        if (shape[d] < 1 || shape[d] > x->shape[d]) nwc_fail("nt_slice_dyn: window %lld larger than axis %d (%lld)", (long long)shape[d], d, (long long)x->shape[d]);
    nt idx = nullptr;
    int64_t st = 1;
    for (int d = r - 1; d >= 0; d--) {
        nt c = dyn_coord(r, d, shape[d], off, 1);
        if (st != 1) c = nt_mul(c, icon(st));
        idx = idx ? nt_add(idx, c) : c;
        st *= x->shape[d];
    }
    if (idx->rank != r) idx = nt_expand(idx, r, shape);
    nt_node *t = nt_gather(x, idx);
    t->a[0] = 1, t->in[2] = off;
    return t;
}
/* the gradient of y = nt_slice_dyn(x, off, ..) given g (y's shape): g inside the window at x's places, 0 elsewhere - a gather
   from g under a mask, which fuses into the sum of x's gradient (no atomics, no zeroed buffer) */
nt nwc_slice_dyn_grad(const nt_node *t, nt g)
{
    const nt_node *x = t->in[0];
    const int r = x->rank;
    nt off = t->in[2], ok = nullptr, idx = nullptr;
    int64_t st = 1;
    for (int d = r - 1; d >= 0; d--) {
        nt c = dyn_coord(r, d, x->shape[d], off, -1);   /* the window's coordinate of x's index i */
        nt in = nt_mul(nt_ge(c, icon(0)), nt_lt(c, icon(t->shape[d])));
        ok = ok ? nt_mul(ok, in) : in;
        c = nt_min(nt_max(c, icon(0)), icon(t->shape[d] - 1));
        if (st != 1) c = nt_mul(c, icon(st));
        idx = idx ? nt_add(idx, c) : c;
        st *= t->shape[d];
    }
    if (idx->rank != r) idx = nt_expand(idx, r, x->shape);
    return nt_where(ok, nt_gather(g, idx), nt_const(0));
}
nt nt_scatter_add(nt idx, nt val, int64_t n)
{
    if (idx->dt == NT_F32) nwc_fail("nt_scatter_add: real indices");
    if (idx->rank != val->rank || memcmp(idx->shape, val->shape, sizeof(int64_t) * (size_t)idx->rank))
        nwc_fail("nt_scatter_add: index and value shapes differ");
    if (val->dt != NT_F32) val = nt_cast(val, NT_F32);
    nt in[2] = {idx, val};
    nt_node *t = nwc_node(OP_SCATTER_ADD, NT_F32, 1, &n, 2, in);
    t->a[0] = n;
    return t;
}

/* ---- compute ---- */
/* a GEMM's operands as a precision site (prec.c: 8 e4m3, 4 e2m1 on the block-scaled mma, lower.c jit.h gmx): only once the
   block-scaled GEMM runs them (until then a site would pass any A/B at its formats unrun, and a table keep the choice);
   NWC_GEMM_SITES=1 makes them sites before (development) */
int nwc_gemm_mx_ok(void)
{
    /* (emit.c's block-scaled GEMM: sm_120a's mma, the bf16 GEMMs; NWC_GEMM_SITES=0 none) */
    const char *e = getenv("NWC_GEMM_SITES"), *gm = getenv("NWC_GEMM");
    if (e) return !strcmp(e, "1");
    return nwc_backend() == BK_GPU && gm && !strcmp(gm, "bf16") && nwc_gpu_has(GPU_MXMMA);
}
static int mm_f32;   /* nt_matmul_f32: the node's a[0] (lower.c: an f32 GEMM whatever NWC_GEMM says) */
nt nt_matmul(nt a, nt b)
{
    if (a->rank < 1 || b->rank < 1) nwc_fail("nt_matmul: scalar operand");
    const int va = a->rank == 1, vb = b->rank == 1;
    if (va) a = nt_reshape(a, 2, (int64_t[]){1, a->shape[0]});
    if (vb) b = nt_reshape(b, 2, (int64_t[]){b->shape[0], 1});
    const int64_t M = a->shape[a->rank - 2], K = a->shape[a->rank - 1], N = b->shape[b->rank - 1];
    if (b->shape[b->rank - 2] != K) {
        char b1[128], b2[128];
        nwc_fail("nt_matmul: %s x %s", nwc_shape_str(a, b1, sizeof b1), nwc_shape_str(b, b2, sizeof b2));
    }
    /* broadcast the batch axes */
    const int br = (a->rank > b->rank ? a->rank : b->rank) - 2;
    int64_t bs[NT_MAXDIM];
    for (int d = 0; d < br; d++) {
        const int ka = d - (br - (a->rank - 2)), kb = d - (br - (b->rank - 2));
        const int64_t x = ka < 0 ? 1 : a->shape[ka], y = kb < 0 ? 1 : b->shape[kb];
        if (x != y && x != 1 && y != 1) nwc_fail("nt_matmul: batch axes do not broadcast");
        bs[d] = x == 1 ? y : x;
    }
    bs[br] = M, bs[br + 1] = K;
    a = nt_expand(a, br + 2, bs);
    bs[br] = K, bs[br + 1] = N;
    b = nt_expand(b, br + 2, bs);
    const nt_dtype dt = promote(a->dt, b->dt);
    if (a->dt != dt) a = nt_cast(a, dt);
    if (b->dt != dt) b = nt_cast(b, dt);
    bs[br] = M, bs[br + 1] = N;
    nt in[2] = {a, b};
    nt t = nwc_node(OP_MATMUL, dt, br + 2, bs, 2, in);
    t->a[0] = mm_f32;
    if (!mm_f32 && nwc_prec_on() && nwc_gemm_mx_ok()) t->a[4] = ++psite, t->a[5] = NWC_W_BF16;   /* NWC_PREC: a site (kind weight; prec.c) */
    if (va || vb) {   /* drop the axes the vectors had added */
        int64_t s[NT_MAXDIM];
        int r = 0;
        for (int d = 0; d < br; d++) s[r++] = bs[d];
        if (!va) s[r++] = M;
        if (!vb) s[r++] = N;
        t = nt_reshape(t, r, s);
    }
    return t;
}

nt nt_matmul_f32(nt a, nt b)
{
    mm_f32 = 1;
    nt t = nt_matmul(a, b);
    mm_f32 = 0;
    return t;
}

/* the output extent of a conv along one axis */
static int64_t conv_out(int64_t in, int k, int s, int p, int d) { return (in + 2 * p - d * (k - 1) - 1) / s + 1; }

static void set_cv(nt_node *t, int nd, const int *stride, const int *pad, const int *dil, int groups)
{
    for (int i = 0; i < 3; i++) {
        t->cv[i] = i < nd && stride ? stride[i] : 1;
        t->cv[3 + i] = i < nd && pad ? pad[i] : 0;
        t->cv[6 + i] = i < nd && dil ? dil[i] : 1;
        if (t->cv[i] < 1 || t->cv[3 + i] < 0 || t->cv[6 + i] < 1) nwc_fail("nt_conv: stride %d pad %d dilation %d", t->cv[i], t->cv[3 + i], t->cv[6 + i]);
    }
    t->cv[9] = groups, t->cv[10] = nd;
}

/* the shape of a stride-1 direct conv (lower.c dconv_ok: 3D, stride and dilation 1, kernels up to 3): NWC_ACT's producers'
   placement evaluates the operands of these in their staging; the implicit GEMM, and the direct conv of a stride 2 (through
   a space-to-depth or parity phases), read their operands stored instead */
int nwc_conv_direct(const nt_node *t)
{
    const nt_node *w = t->in[1];
    if (t->op != OP_CONV || t->cv[10] != 3 || t->cv[9] != 1) return 0;
    for (int i = 0; i < 3; i++)
        if (t->cv[i] != 1 || t->cv[6 + i] != 1 || w->shape[2 + i] > 3 || t->cv[3 + i] > w->shape[2 + i] - 1) return 0;
    return 1;
}

/* ---- block sparsity (nt_sparse_begin): every 3D conv's output masked by the block mask at its resolution ---- */
static struct {
    nt_node *m;            /* the mask at the base resolution [N][1][nb..] (f32), blocks of B voxels over base[] */
    int B;
    int64_t base[3];
    struct { int64_t q; nt_node *m; } pool[8];   /* masks max-pooled by q (resolutions coarser than a block) */
    int npool;
} sp;

void nt_sparse_begin(nt mask, int block, const int64_t base[3])
{
    if (!nwc_cur.open) nwc_fail("nt_sparse_begin: outside a step");
    if (mask->rank != 5 || mask->shape[1] != 1 || block < 1) nwc_fail("nt_sparse_begin: mask [N][1][d][h][w], block >= 1");
    for (int a = 0; a < 3; a++)
        if (mask->shape[2 + a] != (base[a] + block - 1) / block) nwc_fail("nt_sparse_begin: mask extent %lld along axis %d, want %lld", (long long)mask->shape[2 + a], a, (long long)((base[a] + block - 1) / block));
    memset(&sp, 0, sizeof sp);
    sp.m = mask->dt == NT_F32 ? mask : nt_cast(mask, NT_F32), sp.B = block;
    memcpy(sp.base, base, sizeof sp.base);
}
void nt_sparse_end(void) { memset(&sp, 0, sizeof sp); }

nt nt_block_mask(nt x, int block, double below)
{
    if (x->rank != 5 || block < 1) nwc_fail("nt_block_mask: x [N][C][d][h][w], block >= 1");
    int64_t lo[5] = {0}, hi[5] = {0};
    for (int a = 0; a < 3; a++) hi[2 + a] = (x->shape[2 + a] + block - 1) / block * block - x->shape[2 + a];
    nt m = nt_amax(nt_cast(nt_gt(x, nt_full(NT_F32, 0, nullptr, below)), NT_F32), 2, 1);   /* [N][1][d][h][w] */
    if (hi[2] || hi[3] || hi[4]) m = nt_pad(m, lo, hi);
    const int k[3] = {block, block, block};
    return nt_max_pool(m, k, nullptr, nullptr);
}

/* the mask at a conv output's resolution O (made before the conv, so its kernel runs first) and its blocks' extent there */
static nt_node *sparse_mask(const int64_t *O, int64_t *Bo)
{
    int64_t q = 0;
    *Bo = 0;
    for (int a = 0; a < 3; a++) {   /* O = base x (the same factor along each axis) */
        int64_t b = 0, qq = 0;
        if ((sp.B * O[a]) % sp.base[a] == 0) b = sp.B * O[a] / sp.base[a];
        else if (sp.base[a] % O[a] == 0 && (sp.base[a] / O[a]) % sp.B == 0) qq = sp.base[a] / O[a] / sp.B, b = 1;
        else return nullptr;
        if (a && (b != *Bo || qq != q)) return nullptr;
        *Bo = b, q = qq;
    }
    nt_node *m = sp.m;
    if (q > 1) {
        m = nullptr;
        for (int i = 0; i < sp.npool; i++)
            if (sp.pool[i].q == q) m = sp.pool[i].m;
        if (!m) {
            int64_t lo[5] = {0}, hi[5] = {0};
            for (int a = 0; a < 3; a++) hi[2 + a] = (sp.m->shape[2 + a] + q - 1) / q * q - sp.m->shape[2 + a];
            m = hi[2] || hi[3] || hi[4] ? nt_pad(sp.m, lo, hi) : sp.m;
            const int k[3] = {(int)q, (int)q, (int)q};
            m = nt_max_pool(m, k, nullptr, nullptr);
            if (sp.npool < 8) sp.pool[sp.npool].q = q, sp.pool[sp.npool++].m = m;
        }
    }
    for (int a = 0; a < 3; a++)
        if (m->shape[2 + a] * *Bo < O[a]) return nullptr;
    return m;
}
/* y masked: y * the mask upsampled to its blocks; y remembers the mask (the direct conv skips the tiles of its 0 blocks) */
static nt sparse_mul(nt_node *y, nt_node *m, int64_t Bo)
{
    nt u = m;
    if (Bo > 1) u = nt_upsample_nearest(m, (const int[]){(int)Bo, (int)Bo, (int)Bo});
    if (u->shape[2] != y->shape[2] || u->shape[3] != y->shape[3] || u->shape[4] != y->shape[4])
        u = nt_slice(u, (const int64_t[]){0, 0, 0, 0, 0}, (const int64_t[]){u->shape[0], 1, y->shape[2], y->shape[3], y->shape[4]});
    y->smask = m;
    for (int a = 0; a < 3; a++) y->sblk[a] = (int)Bo;
    nt_node *r = nt_mul(y, u);
    if (r->op == OP_MUL && r->in[0] == y) r->sblk[0] = -1;   /* (the masking MUL: lower.c may read it as y) */
    return r;
}

/* NWC_ACT: a ReLU a conv reads through a stored format has its gradient's mask taken from that copy (node qz; ultra's ReLU on
   read): the f32 input is then not kept for the backward. A value that rounds to 0 passes no gradient. NWC_RELU_MASK=f32: off */
static int relu_mask_stored(void)
{
    const char *e = getenv("NWC_RELU_MASK");
    return !(e && !strcmp(e, "f32"));
}

nt nt_conv(nt x, nt w, const int *stride, const int *pad, const int *dil, int groups)
{
    const int nd = x->rank - 2;
    if (nd < 1 || nd > 3 || w->rank != x->rank) nwc_fail("nt_conv: x rank %d, w rank %d (want 3 to 5, equal)", x->rank, w->rank);
    if (groups < 1 || x->shape[1] != w->shape[1] * groups || w->shape[0] % groups)
        nwc_fail("nt_conv: %lld input channels, weights [%lld][%lld], %d groups", (long long)x->shape[1], (long long)w->shape[0],
                 (long long)w->shape[1], groups);
    if (x->dt != NT_F32) x = nt_cast(x, NT_F32);
    if (w->dt != NT_F32) w = nt_cast(w, NT_F32);
    const char *e2 = getenv("NWC_CONV2D_GEMM");
    if (nd == 2 && !(e2 && strcmp(e2, "0"))) {   /* a 2D conv as a 3D one of depth 1: the GPU's direct conv takes it (NWC_CONV2D_GEMM=1: not) */
        const int64_t xs[5] = {x->shape[0], x->shape[1], 1, x->shape[2], x->shape[3]}, ws[5] = {w->shape[0], w->shape[1], 1, w->shape[2], w->shape[3]};
        const int s3[3] = {1, stride ? stride[0] : 1, stride ? stride[1] : 1}, p3[3] = {0, pad ? pad[0] : 0, pad ? pad[1] : 0},
                  d3[3] = {1, dil ? dil[0] : 1, dil ? dil[1] : 1};
        nt y = nt_conv(nt_reshape(x, 5, xs), nt_reshape(w, 5, ws), s3, p3, d3, groups);
        return nt_reshape(y, 4, (int64_t[]){y->shape[0], y->shape[1], y->shape[3], y->shape[4]});
    }
    /* a dilated "same" conv (stride 1, pad d (k - 1) / 2, each extent a multiple of its dilation d) as d^3 undilated convs
       of the interleaved sub-volumes, side by side in the batch (space to batch): the direct conv takes it, where the
       dilated one was a GEMM over an im2col gather (winding's token refiner: 480 x 480 at 24^3, d 2: 25.4 ms, as 8 x 12^3
       Winograd 3.9 ms on an RTX PRO 4500 Blackwell SE; the reorders fuse into the maps around it). NWC_DIL_S2B=0: off */
    const char *ds = getenv("NWC_DIL_S2B");
    if (nd == 3 && groups == 1 && dil && !(ds && !strcmp(ds, "0"))) {
        int ok = 1, any = 0, d[3];
        for (int i = 0; i < 3; i++) {
            const int k = (int)w->shape[2 + i];
            d[i] = dil[i], any |= d[i] > 1;
            ok &= (!stride || stride[i] == 1) && k % 2 == 1 && (pad ? pad[i] : 0) == d[i] * (k - 1) / 2 && x->shape[2 + i] % d[i] == 0;
        }
        if (ok && any) {
            const int64_t N = x->shape[0], C = x->shape[1], q[3] = {x->shape[2] / d[0], x->shape[3] / d[1], x->shape[4] / d[2]};
            nt v = nt_reshape(x, 8, (int64_t[]){N, C, q[0], d[0], q[1], d[1], q[2], d[2]});
            v = nt_reshape(nt_permute(v, (int[]){0, 3, 5, 7, 1, 2, 4, 6}), 5, (int64_t[]){N * d[0] * d[1] * d[2], C, q[0], q[1], q[2]});
            const int p1[3] = {(int)(w->shape[2] - 1) / 2, (int)(w->shape[3] - 1) / 2, (int)(w->shape[4] - 1) / 2};
            nt y = nt_conv(v, w, nullptr, p1, nullptr, 1);
            const int64_t Co = y->shape[1];
            y = nt_reshape(y, 8, (int64_t[]){N, d[0], d[1], d[2], Co, q[0], q[1], q[2]});
            return nt_reshape(nt_permute(y, (int[]){0, 4, 5, 1, 6, 2, 7, 3}), 5, (int64_t[]){N, Co, x->shape[2], x->shape[3], x->shape[4]});
        }
    }
    /* (else a direct conv's group norm and activation of stored tensors, evaluated in its staging: fp8 / mx4 round it there,
       nwc_act_staged) */
    nt_node shape = {.op = OP_CONV, .in = {x, w}};
    set_cv(&shape, nd, stride, pad, dil, groups);
    if (!nwc_conv_direct(&shape) || !nwc_stored_fed(x, 0)) {
        x = nwc_act_quant(x, 0);
        if (x->op == OP_QUANT && x->in[0]->op == OP_RELU && relu_mask_stored()) x->in[0]->qz = x;
        if (nwc_conv_fp8() && nwc_conv_direct(&shape) && nwc_is_stored(x)) x = staged_late(x);   /* (rounded again in the staging: its site's format) */
    }
    else if (!nwc_is_stored(x)) x = nwc_act_staged(x, 0);
    else if (nwc_conv_fp8()) x = staged_late(x);
    int64_t s[NT_MAXDIM] = {x->shape[0], w->shape[0]};
    nt_node *sm = nullptr;
    int64_t Bo = 0;
    if (nd == 3 && sp.m && x->shape[0] == sp.m->shape[0]) {
        int64_t O[3];
        for (int i = 0; i < 3; i++) O[i] = conv_out(x->shape[2 + i], (int)w->shape[2 + i], shape.cv[i], shape.cv[3 + i], shape.cv[6 + i]);
        sm = O[0] > 0 && O[1] > 0 && O[2] > 0 ? sparse_mask(O, &Bo) : nullptr;
    }
    nt in[2] = {x, w};
    nt_node *t = nwc_node(OP_CONV, NT_F32, x->rank, s, 2, in);
    set_cv(t, nd, stride, pad, dil, groups);
    if (nwc_prec_on() && nwc_conv_direct(t)) t->a[4] = ++psite;   /* NWC_PREC: its weight operand's format (a[5], prec.c) */
    for (int i = 0; i < nd; i++) {
        t->shape[2 + i] = conv_out(x->shape[2 + i], (int)w->shape[2 + i], t->cv[i], t->cv[3 + i], t->cv[6 + i]);
        if (t->shape[2 + i] < 1) nwc_fail("nt_conv: no output along spatial axis %d", i);
    }
    if (w->op == OP_MUL && w->a[0] == NWC_MUL_STE && w->a[1] == 2 && groups == 1)   /* 2:4 along the input channels (and outputs) */
        t->a[0] = w->a[2] == NWC_SP_PAIR ? NWC_CSP_PAIR : w->a[2] == NWC_SP_T ? NWC_CSP_CI | NWC_CSP_CO : NWC_CSP_CI;
    return sm ? sparse_mul(t, sm, Bo) : t;
}

/* a 3D conv that cuts its input into patches (kernel = stride, no pad; a U-Net's way down): its data gradient is a matrix product
   a patch. As a direct data gradient it is a kernel a place of the patch, 8 for 2^3, each reading all of g and writing every
   other voxel of its rows (16 x 8 at 256^3: 8.7 ms for 1.5 ms of traffic, RTX 5060 Ti). NWC_DGRAD_PATCH=0: so; 1: on any backend */
static int dgrad_shuffled(const nt_node *f, const nt_node *g, const nt_node *w)
{
    const char *e = getenv("NWC_DGRAD_PATCH");
    if (f->cv[10] != 3 || f->cv[9] != 1 || f->a[0] || g->rank != 5 || (e ? !strcmp(e, "0") : nwc_backend() != BK_GPU)) return 0;
    int64_t n = 1;
    for (int i = 0; i < 3; i++) {
        if (w->shape[2 + i] != f->cv[i] || f->cv[3 + i] || f->cv[6 + i] != 1 || f->in[0]->shape[2 + i] != f->cv[i] * g->shape[2 + i]) return 0;
        n *= f->cv[i];
    }
    return n > 1;
}
/* the gradients of a conv (grad.c): with respect to its input, from the output gradient g and the weights; with respect to
   its weights, from the input x and g. f is the forward conv node, whose geometry they share. */
nt nwc_conv_bwd_data(const nt_node *f, nt g, nt w)
{
    nt in[2] = {g, w};
    int64_t s[NT_MAXDIM];   /* (the input's shape; its channels the weights': grad.c may pass weights sliced to some of them) */
    memcpy(s, f->in[0]->shape, sizeof s);
    s[1] = w->shape[1] * f->cv[9];
    if (dgrad_shuffled(f, g, w)) {   /* g through a 1^3 conv onto the input's channels at every place of the patch, then the patches laid out */
        const int64_t *k = w->shape + 2, *o = g->shape + 2, C = w->shape[1], K = k[0] * k[1] * k[2];
        nt wp = nt_reshape(nt_permute(w, (int[]){1, 2, 3, 4, 0}), 5, (int64_t[]){C * K, w->shape[0], 1, 1, 1});
        nt_node *t = nwc_node(OP_CONV, NT_F32, 5, (int64_t[]){s[0], C * K, o[0], o[1], o[2]}, 2, (nt[]){g, wp});
        set_cv(t, 3, nullptr, nullptr, nullptr, 1);
        t->a[4] = f->a[4], t->a[5] = f->a[5];
        nt y = nt_reshape(t, 8, (int64_t[]){s[0], C, k[0], k[1], k[2], o[0], o[1], o[2]});
        return nt_reshape(nt_permute(y, (int[]){0, 1, 5, 2, 6, 3, 7, 4}), 5, s);
    }
    nt_node *t = nwc_node(OP_CONV_BWD_DATA, NT_F32, f->in[0]->rank, s, 2, in);
    memcpy(t->cv, f->cv, sizeof t->cv);
    t->a[4] = f->a[4], t->a[5] = f->a[5];   /* (the forward conv's weight format) */
    if (f->a[0] & NWC_CSP_CO) t->a[0] = NWC_CSP_CI;   /* (transposable 2:4: its weights 2:4 along its input channels) */
    return t;
}
/* NWC_ACT=mx4 (fp8): the weight gradient of a 3^3 stride-1 pad-1 (z: pad 0 or 1) conv (channels 32k, or padded to it: below) (x 32 voxels or more) on the
   block-scaled mma, its operands rounded to e2m1 (e4m3) blocks of 32 voxels along x (ultra's wgrad.cu): g stochastically under
   NWC_ACT_SR (a 16-bit uniform per value, from the hash of its block and value / 4), x as three views shifted by the x taps,
   nearest (conv_cu.c emit_wgq_*). Where the GPU runs it (NWC_GEMM=bf16, sm_120a); the reference emulates it (ref.c wg_mx) on
   the GPU's graphs, or anywhere under NWC_WG_MX=1 (the tests); NWC_WG_MX=0: off. Returns the format (0: none) */
/* (a weight gradient of these conv geometry, weight shape ws, input x, gradient g: 1 where it may run on the block-scaled mma) */
static int wg_mx_ok(const int *cv, const int64_t *ws, const nt_node *x, const nt_node *g)
{
    const char *m = getenv("NWC_WG_MX"), *gm = getenv("NWC_GEMM"), *nd = getenv("NWC_NO_DCONV");
    if ((m && !strcmp(m, "0")) || cv[10] != 3 || cv[9] != 1 || x->rank != 5) return 0;
    /* (z pad 0 too: the z halo given by the input, mega2's MEGA2_SLAB slabs; conv_cu.c plan wo. NWC_WG_MXZ0=0: pad 1 only) */
    const char *z0 = getenv("NWC_WG_MXZ0");
    for (int i = 0; i < 3; i++)
        if (cv[i] != 1 || (cv[3 + i] != 1 && (i || cv[3] || (z0 && !strcmp(z0, "0")))) || cv[6 + i] != 1 || ws[2 + i] != 3) return 0;
    /* other channel counts are padded to 32 with zero channels (conv_cu.c) where at least 60% of the products are real
       (winding's 112 x 56, 176 x 88 decoder levels, its 65 -> 32 head conv; papyrus' 16-channel ones, 25-37%, stay bf16: the
       rounding prep is instruction bound on the padding there, 312 -> 321 ms a step). NWC_WG_MXPAD=0: multiples of 32 only,
       =1: any count */
    const char *mp = getenv("NWC_WG_MXPAD");
    const int64_t ci = x->shape[1], co = g->shape[1], cip = (ci + 31) / 32 * 32, cop = (co + 31) / 32 * 32;
    const int pad = !(mp && !strcmp(mp, "0")), any = mp && !strcmp(mp, "1");
    /* rows under 32 voxels: one 32-voxel block a row, zeros past it, where at least 60% of it is real (mega's 24^3 256-channel
       level, 11 wgrads at x1.5 the bf16 floor, 21.5 ms a step of mega ft Q3 on a 5060 Ti, job 857; not 12^3). NWC_WG_MXW=0: 32 or more */
    const char *mw = getenv("NWC_WG_MXW");
    const int64_t W = x->shape[4];
    if ((W < 32 && ((mw && !strcmp(mw, "0")) || 5 * W < 3 * 32)) || ((ci % 32 || co % 32) && (!pad || (!any && 5 * ci * co < 3 * cip * cop)))) return 0;
    if (m && !strcmp(m, "1")) return 1;
    return nwc_backend() == BK_GPU && gm && !strcmp(gm, "bf16") && !(nd && strcmp(nd, "0")) && nwc_gpu_has(GPU_MXMMA);
}
/* NWC_PREC (search, auto): a site's choice decides it (prec.c apply: the weight site 4, or 8 with its input stored MX) */
int nwc_wg_mx_ok(const nt_node *t) { return t->op == OP_CONV_BWD_WEIGHT && wg_mx_ok(t->cv, t->shape, t->in[0], t->in[1]); }
static int wg_mx(const nt_node *f, const nt_node *x, const nt_node *g)
{
    const char *e = getenv("NWC_ACT");
    if (!e || nwc_prec_on()) return 0;
    /* (NWC_WG_FMT=fp8: the weight gradient's operands e4m3 under NWC_ACT=mx4 too - fp4 storage, 8-bit gradient products) */
    const char *wf = getenv("NWC_WG_FMT");
    const int fmt = wf && !strcmp(wf, "fp8") ? NT_FMT_MX8 : !strcmp(e, "mx4") ? NT_FMT_MX4 : !strcmp(e, "fp8") ? NT_FMT_MX8 : 0;
    return fmt && wg_mx_ok(f->cv, f->in[1]->shape, x, g) ? fmt : 0;
}
nt nwc_conv_bwd_weight(const nt_node *f, nt x, nt g) { return nwc_conv_bwd_weight_ci(f, x, g, 0); }
/* (ci: the weight gradient over that many input channels only, x those channels - a concat part's; 0: all) */
nt nwc_conv_bwd_weight_ci(const nt_node *f, nt x, nt g, int64_t ci)
{
    nt in[2] = {x, g};
    int64_t ws[NT_MAXDIM];
    memcpy(ws, f->in[1]->shape, sizeof(int64_t) * (size_t)f->in[1]->rank);
    if (ci) ws[1] = ci;
    nt_node *t = nwc_node(OP_CONV_BWD_WEIGHT, NT_F32, f->in[1]->rank, ws, 2, in);
    memcpy(t->cv, f->cv, sizeof t->cv);
    t->a[4] = f->a[4], t->a[5] = f->a[5];
    const char *sr = getenv("NWC_ACT_SR");
    if ((t->a[6] = wg_mx(f, x, g))) t->a[7] = sr && strcmp(sr, "0") ? (int64_t)(nwc_hash(0x3a6f00d5ull, qseq++) | 1) : 0;
    return t;
}

/* ---- attention as one node (lowered to a flash-attention kernel: emit.c on the CPU, attn_cu.c on the GPU) ---- */
int nwc_attn_fused(nt q, nt v)
{
    const char *e = getenv("NWC_ATTN"), *g = getenv("NWC_GEMM");
    if (e && !strcmp(e, "0")) return 0;
    if (nt_dim(q, -1) > 128 || nt_dim(v, -1) > 128 || q->rank < 2) return 0;
    if (e && !strcmp(e, "1")) return 1;
    if (nwc_backend() != BK_GPU) return 0;
    /* f32: the tiled kernels (attn_cu.c) from 2^24 scores, 2^26 past head dim 96 (winding at 96^3, 1733^2 x 10 heads: train
       step 421 ms composite, 385 fused; at 192^3 the composite would need 7.6 GB a block) */
    int64_t sc = nt_dim(q, -2) * nt_dim(v, -2);
    for (int d = 0; d < q->rank - 2; d++) sc *= q->shape[d];
    const int tiled = nt_dim(q, -1) <= 96 && nt_dim(v, -1) <= 96;   /* (the tiled backward fits: head dims to 96) */
    return (g && !strcmp(g, "bf16")) || sc >= (int64_t)1 << 26 || (tiled && sc >= (int64_t)1 << 24);
}

nt nwc_attention(nt q, nt k, nt v, nt mask, int causal, int64_t win)
{
    const int r = q->rank;
    if (r < 2 || k->rank != r || v->rank != r) nwc_fail("attention: ranks %d %d %d", q->rank, k->rank, v->rank);
    const int64_t Sq = q->shape[r - 2], D = q->shape[r - 1], Sk = k->shape[r - 2], Dv = v->shape[r - 1];
    if (k->shape[r - 1] != D || v->shape[r - 2] != Sk) nwc_fail("attention: q [%lld][%lld], k [%lld][%lld], v [%lld][%lld]", (long long)Sq,
                                                              (long long)D, (long long)k->shape[r - 2], (long long)k->shape[r - 1],
                                                              (long long)v->shape[r - 2], (long long)Dv);
    int64_t bs[NT_MAXDIM];
    for (int d = 0; d < r - 2; d++) {
        const int64_t a = q->shape[d], b = k->shape[d], c = v->shape[d], m = a > b ? (a > c ? a : c) : b > c ? b : c;
        if ((a != 1 && a != m) || (b != 1 && b != m) || (c != 1 && c != m)) nwc_fail("attention: batch axis %d does not broadcast", d);
        bs[d] = m;
    }
    nt in[4];
    bs[r - 2] = Sq, bs[r - 1] = D, in[0] = nt_expand(q->dt == NT_F32 ? q : nt_cast(q, NT_F32), r, bs);
    bs[r - 2] = Sk, in[1] = nt_expand(k->dt == NT_F32 ? k : nt_cast(k, NT_F32), r, bs);
    bs[r - 1] = Dv, in[2] = nt_expand(v->dt == NT_F32 ? v : nt_cast(v, NT_F32), r, bs);
    if (mask) {
        int64_t ms[NT_MAXDIM];
        for (int d = 0; d < r; d++) ms[d] = d < r - mask->rank ? 1 : mask->shape[d - (r - mask->rank)];
        if (mask->rank > r) nwc_fail("attention: mask rank %d", mask->rank);
        bs[r - 2] = Sq, bs[r - 1] = Sk;
        in[3] = nt_expand(nt_reshape(mask->dt == NT_F32 ? mask : nt_cast(mask, NT_F32), r, ms), r, bs);
    }
    bs[r - 2] = Sq, bs[r - 1] = Dv + 1;
    nt_node *t = nwc_node(OP_ATTN, NT_F32, r, bs, mask ? 4 : 3, in);
    t->a[0] = causal ? 1 : 0, t->a[1] = win > 0 ? win : 0, t->a[2] = mask ? 1 : 0;
    if (nwc_prec_on()) t->a[4] = ++psite;   /* NWC_PREC: a site (kind weight): 4 the fp8 forward (a[5] 1, lower.c), else bf16 */
    int64_t lo[NT_MAXDIM] = {0}, hi[NT_MAXDIM];
    for (int d = 0; d < r; d++) hi[d] = bs[d];
    hi[r - 1] = Dv;
    nt o = nt_slice(t, lo, hi);
    /* NWC_ATTN_SAVE=1: a bf16 attention's output stored bf16 (else the f32 output itself, Dv + 1 floats a query, read by its
       forward's readers and the backward): o, and the log-sum-exp as two bf16 (hi = its bf16 rounding, lo = bf16 of the rest: 16
       bits), Dv + 2 halves a query, written right after the attention; every reader, the backward's too, reads that copy. Off by
       default: megadv M3 at 224 (vast job 622) held 234 MB less live (23878 -> 23644 MB, its attention stash 498 MB -> 0) for
       1.4% more step time (6020 -> 6105 ms), the copy's writer not yet fused into the attention */
    const char *sv = getenv("NWC_ATTN_SAVE");
    if (sv && strcmp(sv, "0") && nwc_backend() == BK_GPU && nwc_gemm_eps() >= 0x1p-8) {   /* (an attention in bf16) */
        int64_t l0[NT_MAXDIM] = {0}, l1[NT_MAXDIM];
        memcpy(l1, bs, sizeof l1), l0[r - 1] = Dv;
        nt L = nt_detach(nt_slice(t, l0, l1)), H = nt_quant(L, NT_FMT_BF16);   /* (no gradient: the backward's own) */
        nt Lo = nt_where(nt_gt(L, nt_const(-1e30)), nt_sub(L, H), nt_const(0));
        nt c = nt_concat(3, (nt[]){o, H, Lo}, r - 1);
        const int64_t C = Dv + 2, M = nwc_numel(c) / C;
        nt x = nt_reshape(nt_transpose(nt_reshape(c, 2, (int64_t[]){M, C}), 0, 1), 3, (int64_t[]){1, C, M});
        nt q = nwc_quant_store(x, NT_FMT_BF16, 0);
        t->asave = nt_reshape(nt_transpose(nt_reshape(q, 2, (int64_t[]){C, M}), 0, 1), r, c->shape);
        o = nt_slice(t->asave, lo, hi);   /* (the forward's readers too - a bf16 GEMM rounds its operand so anyway - and a weight
                                             gradient of theirs: the f32 output read by the copy's writer alone) */
    }
    return o;
}

nt nwc_attn_bwd(const nt_node *f, nt dO)
{
    const int r = f->rank;
    const int64_t Sq = f->shape[r - 2], D = f->in[0]->shape[r - 1], Sk = f->in[1]->shape[r - 2], Dv = f->in[2]->shape[r - 1];
    int64_t s[NT_MAXDIM];
    memcpy(s, f->shape, sizeof s);
    s[r - 2] = Sq * D + Sk * D + Sk * Dv;
    nt in[7] = {f->in[0], f->in[1], f->in[2], (nt)f, dO, f->a[2] ? f->in[3] : nullptr};
    int nin = f->a[2] ? 6 : 5, isv = 0, irs = 0;
    nt o = (nt)f;   /* (o and the log-sum-exp read from f, or from its bf16 copy: a[3] its input + 1, lower.c attn_kernel) */
    const int fa2 = nwc_attn_fa2(Sk, D, Dv);
    if (f->asave && nin + 1 + fa2 <= 7) in[nin++] = o = f->asave, isv = nin;   /* (with a mask and the rowsum: no room, f itself) */
    if (fa2) {   /* (the tensor-core backward's rowsum(dO o), its own kernel: attn_cu.c emit_bwd2; a[6] its input + 1) */
        int64_t lo[NT_MAXDIM] = {0}, hi[NT_MAXDIM];
        memcpy(hi, o->shape, sizeof hi);
        hi[r - 1] = Dv;
        in[nin++] = nt_sum(nt_mul(dO, nt_slice(o, lo, hi)), 1u << (r - 1), 1), irs = nin;
    }
    nt_node *t = nwc_node(OP_ATTN_BWD, NT_F32, r - 1, s, nin, in);
    t->a[0] = f->a[0], t->a[1] = f->a[1], t->a[2] = f->a[2], t->a[3] = isv, t->a[6] = irs;
    return t;
}
