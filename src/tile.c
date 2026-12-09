/* Whole-volume inference: the receptive field of a net from its graph, tiles sized to the memory budget, streamed through.

   Field analysis (one spatial axis at a time): the net is built on a probe input [1][cin][P][m][m] (P along the axis) and
   every element of every node gets the interval of input coordinates along the axis it depends on, propagated forward
   through the graph: elementwise ops and movement map indices, reductions and matmuls take unions (a constant operand's
   zeros skipped, so an interpolation matrix is a band), convs the union over their taps, gathers and scatters follow their
   (constant) index tables. A reduction whose result spans most of the probe while its operands are local is a statistic
   (group norm): its value counts as position free, and the net as not exact. From the output's intervals: the period A (the
   smallest shift of the input that shifts every interior output's field by the same amount: strides, pool and window grids)
   and, per output residue modulo the period, the field's offsets. A tile of length T (a multiple of A, at an origin that is
   one) computes exactly the outputs whose field lies in it; at the volume's borders the tile's border is the volume's, so
   those outputs are exact too. The probe grows until the interior shows two periods; a field that never fits (attention
   over all tokens) makes the axis untileable.

   Tiles: the largest (cube, clamped to the volume) whose lowered program (plan.c's arena) and parameters fit the budget; along
   an axis the origins step by the valid core (less any overlap), the last tile flush with the volume's end. A reader thread
   fills the next tile's input while the device computes this one; outputs are accumulated with weights (1 or a gaussian
   about the tile's centre) over each tile's valid region and divided by the weight sum. */
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include "jit.h"
#include "nt_data.h"

extern jmp_buf *nwc_fail_jmp;
extern char nwc_fail_msg[256];

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* ======== field analysis ======== */
typedef struct { int16_t lo, hi; } iv;
static const iv EMPTY = {32767, -32768};
static inline iv un(iv a, iv b) { return (iv){a.lo < b.lo ? a.lo : b.lo, a.hi > b.hi ? a.hi : b.hi}; }

typedef struct {
    nt_node *t;
    iv *v;          /* numel intervals, or null: depends on no position */
    int glob;       /* depends on a statistic of the whole input */
    int users;
    double *cv;     /* constant values (evaluated on demand) */
    int cvown;
} ninfo;

typedef struct {
    ninfo *n;
    int nn;
    nt_node *x;
    int axis;       /* 0..2 */
    int64_t P;
    int fail;
} actx;

static int byid(const void *a, const void *b)
{
    const uint64_t x = (*(nt_node *const *)a)->id, y = (*(nt_node *const *)b)->id;
    return (x > y) - (x < y);
}
static ninfo *info(actx *c, const nt_node *t)
{
    int lo = 0, hi = c->nn - 1;
    while (lo <= hi) {
        const int m = (lo + hi) / 2;
        if (c->n[m].t->id == t->id) return &c->n[m];
        if (c->n[m].t->id < t->id) lo = m + 1;
        else hi = m - 1;
    }
    return nullptr;
}

/* the nodes the root needs, by id */
static nt_node **collect(nt_node *root, int *n)
{
    int cap = 256, m = 0, sp = 0, scap = 256;
    nt_node **all = malloc((size_t)cap * sizeof *all), **st = malloc((size_t)scap * sizeof *st);
    st[sp++] = root;
    /* (a visited set by pointer: an open-addressing table) */
    size_t hcap = 1 << 12, hn = 0;
    nt_node **h = calloc(hcap, sizeof *h);
    while (sp) {
        nt_node *t = st[--sp];
        size_t k = ((uintptr_t)t >> 4) * 0x9E3779B97F4A7C15ull & (hcap - 1);
        int seen = 0;
        while (h[k]) {
            if (h[k] == t) { seen = 1; break; }
            k = (k + 1) & (hcap - 1);
        }
        if (seen) continue;
        h[k] = t, hn++;
        if (2 * hn > hcap) {
            nt_node **o = h;
            const size_t oc = hcap;
            hcap *= 2, h = calloc(hcap, sizeof *h);
            for (size_t i = 0; i < oc; i++)
                if (o[i]) {
                    size_t q = ((uintptr_t)o[i] >> 4) * 0x9E3779B97F4A7C15ull & (hcap - 1);
                    while (h[q]) q = (q + 1) & (hcap - 1);
                    h[q] = o[i];
                }
            free(o);
        }
        if (m == cap) all = realloc(all, (size_t)(cap *= 2) * sizeof *all);
        all[m++] = t;
        for (int i = 0; i < t->nin; i++) {
            if (sp == scap) st = realloc(st, (size_t)(scap *= 2) * sizeof *st);
            st[sp++] = t->in[i];
        }
    }
    free(h), free(st);
    qsort(all, (size_t)m, sizeof *all, byid);
    *n = m;
    return all;
}

static void strides(const nt_node *t, int64_t *s)
{
    int64_t a = 1;
    for (int d = t->rank - 1; d >= 0; d--) s[d] = a, a *= t->shape[d];
}

/* constant values of a position-free node (inputs as stored; anything else by the reference interpreter), or null if too big */
static const double *cvals(actx *c, nt_node *t)
{
    ninfo *f = info(c, t);
    if (f->cv) return f->cv;
    const int64_t n = nwc_numel(t);
    if (n > (1 << 26)) return nullptr;
    if (t->op == OP_INPUT && t->raw) {
        f->cv = malloc((size_t)(n ? n : 1) * sizeof *f->cv), f->cvown = 1;
        for (int64_t i = 0; i < n; i++)
            f->cv[i] = t->dt == NT_F32 ? ((const float *)t->raw)[i] : t->dt == NT_I32 ? ((const int32_t *)t->raw)[i] : ((const uint8_t *)t->raw)[i];
        return f->cv;
    }
    if (!t->val) nwc_ref_run(1, &t);
    f->cv = t->val;
    return f->cv;
}

/* a constant operand seen through one expand: its values and their strides over t's shape */
static const double *cexp(actx *c, nt_node *t, int64_t *st)
{
    nt_node *s = t->op == OP_EXPAND ? t->in[0] : t;
    int64_t ss[NT_MAXDIM];
    strides(s, ss);
    for (int d = 0; d < t->rank; d++) st[d] = s->shape[d] == 1 && t->shape[d] != 1 ? 0 : ss[d];
    return cvals(c, s);
}

static iv *nalloc(int64_t n)
{
    iv *v = malloc((size_t)(n ? n : 1) * sizeof *v);
    if (!v) nwc_fail("out of memory (field analysis)");
    for (int64_t i = 0; i < n; i++) v[i] = EMPTY;
    return v;
}

/* out[i] = in[map(i)] for movement ops; pad / slice / flip / permute / expand by strides, -1 where outside */
static void move(const nt_node *t, const iv *in, iv *out)
{
    const nt_node *s = t->in[0];
    int64_t ss[NT_MAXDIM], st[NT_MAXDIM] = {0}, base = 0, lo[NT_MAXDIM] = {0}, ext[NT_MAXDIM];
    strides(s, ss);
    const int r = t->rank;
    for (int d = 0; d < r; d++) ext[d] = t->shape[d];
    switch (t->op) {
    case OP_PERMUTE: for (int d = 0; d < r; d++) st[d] = ss[t->a[d]]; break;
    case OP_EXPAND: for (int d = 0; d < r; d++) st[d] = s->shape[d] == 1 && t->shape[d] != 1 ? 0 : ss[d]; break;
    case OP_SLICE: for (int d = 0; d < r; d++) st[d] = ss[d], base += t->a[d] * ss[d]; break;
    case OP_FLIP:
        for (int d = 0; d < r; d++)
            if (t->a[0] >> d & 1) st[d] = -ss[d], base += (t->shape[d] - 1) * ss[d];
            else st[d] = ss[d];
        break;
    case OP_PAD: for (int d = 0; d < r; d++) st[d] = ss[d], lo[d] = t->a[d], base -= t->a[d] * ss[d]; break;
    default: break;
    }
    const int64_t n = nwc_numel(t);
    int64_t idx[NT_MAXDIM] = {0}, f = base;
    for (int64_t i = 0; i < n; i++) {
        int ok = 1;
        if (t->op == OP_PAD)
            for (int d = 0; d < r; d++) ok &= idx[d] >= lo[d] && idx[d] < lo[d] + s->shape[d];
        out[i] = ok ? in[f] : EMPTY;
        for (int d = r - 1; d >= 0; d--) {
            f += st[d];
            if (++idx[d] < ext[d]) break;
            f -= st[d] * ext[d], idx[d] = 0;
        }
    }
}

static void analyse_node(actx *c, ninfo *f)
{
    nt_node *t = f->t;
    const int64_t n = nwc_numel(t);
    int pos = 0;
    for (int i = 0; i < t->nin; i++) {
        ninfo *g = info(c, t->in[i]);
        pos |= g->v != nullptr, f->glob |= g->glob;
    }
    if (t == c->x) {   /* the probe: its coordinate along the axis */
        f->v = nalloc(n);
        int64_t st[NT_MAXDIM];
        strides(t, st);
        const int ax = 2 + c->axis;
        for (int64_t i = 0; i < n; i++) {
            const int16_t q = (int16_t)(i / st[ax] % t->shape[ax]);
            f->v[i] = (iv){q, q};
        }
        return;
    }
    if (!pos || t->nin == 0) return;
    const iv *A = t->nin > 0 ? info(c, t->in[0])->v : nullptr, *B = t->nin > 1 ? info(c, t->in[1])->v : nullptr,
             *Cc = t->nin > 2 ? info(c, t->in[2])->v : nullptr;
    switch (t->op) {
    case OP_RESHAPE:
        f->v = nalloc(n);
        memcpy(f->v, A, (size_t)n * sizeof *A);
        return;
    case OP_PERMUTE: case OP_EXPAND: case OP_SLICE: case OP_PAD: case OP_FLIP:
        f->v = nalloc(n);
        move(t, A, f->v);
        return;
    case OP_SUM: case OP_AMAX: {
        f->v = nalloc(n);
        const nt_node *s = t->in[0];
        int64_t os[NT_MAXDIM], st[NT_MAXDIM], idx[NT_MAXDIM] = {0};
        strides(t, os);
        for (int d = 0; d < s->rank; d++) st[d] = t->a[0] >> d & 1 ? 0 : os[d];
        const int64_t m = nwc_numel(s);
        int64_t o = 0, wmax = 0;
        for (int64_t i = 0; i < m; i++) {
            if (A[i].hi >= A[i].lo) {
                f->v[o] = un(f->v[o], A[i]);
                if (A[i].hi - A[i].lo > wmax) wmax = A[i].hi - A[i].lo;
            }
            for (int d = s->rank - 1; d >= 0; d--) {
                o += st[d];
                if (++idx[d] < s->shape[d]) break;
                o -= st[d] * s->shape[d], idx[d] = 0;
            }
        }
        int64_t span = 0;
        for (int64_t i = 0; i < n; i++)
            if (f->v[i].hi - f->v[i].lo > span) span = f->v[i].hi - f->v[i].lo;
        if (2 * span >= c->P && 4 * wmax < c->P) {   /* a statistic of the whole input */
            free(f->v), f->v = nullptr, f->glob = 1;
        }
        return;
    }
    case OP_MATMUL: {
        f->v = nalloc(n);
        const nt_node *a = t->in[0], *b = t->in[1];
        const int r = t->rank;
        const int64_t M = t->shape[r - 2], N = t->shape[r - 1], K = a->shape[r - 1], nb = n / (M * N);
        int64_t sa[NT_MAXDIM], sb[NT_MAXDIM];
        const double *ca = A ? nullptr : cexp(c, t->in[0], sa), *cb = B ? nullptr : cexp(c, t->in[1], sb);
        int64_t bidx[NT_MAXDIM] = {0};
        for (int64_t bi = 0; bi < nb; bi++) {
            int64_t oa = 0, ob = 0;
            if (ca || cb)
                for (int d = 0; d < r - 2; d++) oa += bidx[d] * (ca ? sa[d] : 0), ob += bidx[d] * (cb ? sb[d] : 0);
            iv *o = f->v + bi * M * N;
            const iv *pa = A ? A + bi * M * K : nullptr, *pb = B ? B + bi * K * N : nullptr;
            if (pa && pb) {
                iv *ra = nalloc(M), *cbv = nalloc(N);
                for (int64_t m = 0; m < M; m++)
                    for (int64_t k = 0; k < K; k++) ra[m] = un(ra[m], pa[m * K + k]);
                for (int64_t k = 0; k < K; k++)
                    for (int64_t j = 0; j < N; j++) cbv[j] = un(cbv[j], pb[k * N + j]);
                for (int64_t m = 0; m < M; m++)
                    for (int64_t j = 0; j < N; j++) o[m * N + j] = un(ra[m], cbv[j]);
                free(ra), free(cbv);
            } else if (pa) {   /* b constant: its nonzeros */
                for (int64_t k = 0; k < K; k++)
                    for (int64_t j = 0; j < N; j++) {
                        if (cb && cb[ob + k * sb[r - 2] + j * sb[r - 1]] == 0) continue;
                        for (int64_t m = 0; m < M; m++) o[m * N + j] = un(o[m * N + j], pa[m * K + k]);
                    }
            } else {
                for (int64_t m = 0; m < M; m++)
                    for (int64_t k = 0; k < K; k++) {
                        if (ca && ca[oa + m * sa[r - 2] + k * sa[r - 1]] == 0) continue;
                        for (int64_t j = 0; j < N; j++) o[m * N + j] = un(o[m * N + j], pb[k * N + j]);
                    }
            }
            for (int d = r - 3; d >= 0; d--) {
                if (++bidx[d] < t->shape[d]) break;
                bidx[d] = 0;
            }
        }
        return;
    }
    case OP_CONV: {
        f->v = nalloc(n);
        const nt_node *x = t->in[0], *w = t->in[1];
        const int nd = t->cv[10];
        int64_t X[3] = {1, 1, 1}, O[3] = {1, 1, 1}, Kk[3] = {1, 1, 1};
        for (int i = 0; i < nd; i++) X[i] = x->shape[2 + i], O[i] = t->shape[2 + i], Kk[i] = w->shape[2 + i];
        const int64_t NB = x->shape[0], Ci = x->shape[1], Co = t->shape[1], XV = X[0] * X[1] * X[2], OV = O[0] * O[1] * O[2];
        iv wu = EMPTY;
        if (B)
            for (int64_t i = 0; i < nwc_numel(w); i++) wu = un(wu, B[i]);
        iv *U = nalloc(XV);
        for (int64_t b = 0; b < NB; b++) {
            for (int64_t i = 0; i < XV; i++) U[i] = EMPTY;
            for (int64_t ci = 0; ci < Ci; ci++)
                for (int64_t i = 0; i < XV; i++) U[i] = un(U[i], A[(b * Ci + ci) * XV + i]);
            for (int64_t oz = 0; oz < O[0]; oz++)
                for (int64_t oy = 0; oy < O[1]; oy++)
                    for (int64_t ox = 0; ox < O[2]; ox++) {
                        iv u = wu;
                        for (int64_t kz = 0; kz < Kk[0]; kz++) {
                            const int64_t iz = oz * t->cv[0] - t->cv[3] + kz * t->cv[6];
                            if (iz < 0 || iz >= X[0]) continue;
                            for (int64_t ky = 0; ky < Kk[1]; ky++) {
                                const int64_t iy = oy * t->cv[1] - t->cv[4] + ky * t->cv[7];
                                if (iy < 0 || iy >= X[1]) continue;
                                for (int64_t kx = 0; kx < Kk[2]; kx++) {
                                    const int64_t ix = ox * t->cv[2] - t->cv[5] + kx * t->cv[8];
                                    if (ix < 0 || ix >= X[2]) continue;
                                    u = un(u, U[(iz * X[1] + iy) * X[2] + ix]);
                                }
                            }
                        }
                        const int64_t o = (oz * O[1] + oy) * O[2] + ox;
                        for (int64_t co = 0; co < Co; co++) f->v[(b * Co + co) * OV + o] = u;
                    }
        }
        free(U);
        return;
    }
    case OP_GATHER: {
        f->v = nalloc(n);
        const double *ix = B ? nullptr : cvals(c, t->in[1]);
        const int64_t ns = nwc_numel(t->in[0]);
        iv all = EMPTY;
        if (!ix && A)
            for (int64_t i = 0; i < ns; i++) all = un(all, A[i]);
        for (int64_t i = 0; i < n; i++) {
            iv u = B ? B[i] : EMPTY;
            if (ix) {
                const int64_t k = (int64_t)ix[i];
                if (A && k >= 0 && k < ns) u = un(u, A[k]);
            } else u = un(u, all);
            f->v[i] = u;
        }
        return;
    }
    case OP_SCATTER_ADD: {
        f->v = nalloc(n);
        const double *ix = A ? nullptr : cvals(c, t->in[0]);
        const int64_t m = nwc_numel(t->in[1]);
        iv all = EMPTY;
        for (int64_t i = 0; i < m; i++) all = un(all, un(B ? B[i] : EMPTY, A ? A[i] : EMPTY));
        for (int64_t i = 0; i < m; i++) {
            if (!ix) break;
            const int64_t k = (int64_t)ix[i];
            if (B && k >= 0 && k < n) f->v[k] = un(f->v[k], B[i]);
        }
        if (!ix)
            for (int64_t i = 0; i < n; i++) f->v[i] = all;
        return;
    }
    case OP_QUANT:
        f->v = nalloc(n);
        memcpy(f->v, A, (size_t)n * sizeof *A);
        if (t->a[0] == NT_FMT_MX4 || t->a[0] == NT_FMT_MX8) {   /* a scale per 32 along the block axis */
            const int ax = t->a[1] ? (int)t->a[1] - 1 : t->rank - 1;
            int64_t st[NT_MAXDIM];
            strides(t, st);
            const int64_t L = t->shape[ax];
            for (int64_t i = 0; i < n; i++) {
                const int64_t q = i / st[ax] % L, b0 = q / 32 * 32, base = i - q * st[ax];
                iv u = EMPTY;
                for (int64_t j = b0; j < b0 + 32 && j < L; j++) u = un(u, A[base + j * st[ax]]);
                f->v[i] = u;
            }
        }
        return;
    default:
        break;
    }
    if (t->op >= OP_NEG && t->op <= OP_WHERE) {   /* elementwise: equal shapes */
        f->v = nalloc(n);
        for (int64_t i = 0; i < n; i++) {
            iv u = A ? A[i] : EMPTY;
            if (B) u = un(u, B[i]);
            if (Cc) u = un(u, Cc[i]);
            f->v[i] = u;
        }
        return;
    }
    /* anything else (the conv gradients): every output on every input */
    iv all = EMPTY;
    for (int i = 0; i < t->nin; i++) {
        const iv *v = info(c, t->in[i])->v;
        if (v)
            for (int64_t j = 0, m = nwc_numel(t->in[i]); j < m; j++) all = un(all, v[j]);
    }
    f->v = nalloc(n);
    for (int64_t i = 0; i < n; i++) f->v[i] = all;
}

/* the field of each output position along the axis: F[j] (Q of them) */
typedef struct {
    int64_t num, den, A, P, Q;   /* output = input x num / den; period A (input voxels); the probe */
    int64_t *lo, *hi;            /* per output residue mod A num / den: the field relative to an aligned origin */
    int glob, cout, untileable;
} axres;

/* build the net on x [1][cin][probe]; 0, or -1 if the net does not take that size */
static int build(nt_net_fn net, void *ctx, int cin, const int64_t pr[3], float *zeros, nt *x, nt *y)
{
    jmp_buf jb;
    nt_step_begin();
    if (setjmp(jb)) {
        nwc_fail_jmp = nullptr;
        nwc_step_abort();
        return -1;
    }
    nwc_fail_jmp = &jb;
    *x = nt_input(NT_F32, 5, (int64_t[]){1, cin, pr[0], pr[1], pr[2]}, zeros);
    *y = net(ctx, *x);
    nwc_fail_jmp = nullptr;
    if (nt_rank(*y) != 5 || nt_dim(*y, 0) != 1) {
        nwc_step_abort();
        fprintf(stderr, "nwc: nt_infer_volume: the net's output is not [1][C][d][h][w]\n");
        return -1;
    }
    return 0;
}

/* analyse axis a on a probe; 0 done, 1 the probe is too small, -1 the net does not build */
static int field_axis(nt_net_fn net, void *ctx, int cin, int a, const int64_t pr[3], axres *r)
{
    const int64_t vox = pr[0] * pr[1] * pr[2] * cin;
    float *zeros = calloc((size_t)vox, sizeof *zeros);
    nt x, y;
    if (build(net, ctx, cin, pr, zeros, &x, &y)) return free(zeros), -1;
    actx c = {.x = x, .axis = a, .P = pr[a]};
    nt_node **all = collect(y, &c.nn);
    c.n = calloc((size_t)c.nn, sizeof *c.n);
    for (int i = 0; i < c.nn; i++) c.n[i].t = all[i];
    for (int i = 0; i < c.nn; i++)
        for (int k = 0; k < all[i]->nin; k++) info(&c, all[i]->in[k])->users++;
    for (int i = 0; i < c.nn; i++) {
        analyse_node(&c, &c.n[i]);
        for (int k = 0; k < all[i]->nin; k++) {   /* inputs no one else needs: freed */
            ninfo *g = info(&c, all[i]->in[k]);
            if (--g->users == 0 && g->t != y) free(g->v), g->v = nullptr;
        }
    }
    ninfo *fy = info(&c, y);
    const int64_t P = pr[a], Q = y->shape[2 + a], cout = y->shape[1];
    r->cout = (int)cout, r->glob = fy->glob, r->P = P, r->Q = Q;
    int64_t g = P, h = Q;
    while (h) { const int64_t t = g % h; g = h, h = t; }
    r->num = Q / g, r->den = P / g;
    /* the field of each output position */
    iv *F = nalloc(Q);
    if (fy->v) {
        int64_t st[NT_MAXDIM];
        strides(y, st);
        for (int64_t i = 0, n = nwc_numel(y); i < n; i++) {
            const int64_t j = i / st[2 + a] % Q;
            F[j] = un(F[j], fy->v[i]);
        }
    }
    for (int i = 0; i < c.nn; i++) {
        free(c.n[i].v);
        if (c.n[i].cvown) free(c.n[i].cv);
    }
    free(c.n), free(all), free(zeros);
    nwc_step_abort();
    /* interior outputs: fields clear of the probe's borders */
    char *in = calloc((size_t)Q, 1);
    int64_t ni = 0;
    for (int64_t j = 0; j < Q; j++) ni += in[j] = F[j].lo >= 1 && F[j].hi <= P - 2 && F[j].lo <= F[j].hi;
    int rc = 1;
    for (int64_t A = r->den; ni && A * 3 <= P; A += r->den) {
        const int64_t sq = A * r->num / r->den;   /* the shift in output positions */
        int ok = 1, pairs = 0;
        for (int64_t j = 0; j + sq < Q && ok; j++)
            if (in[j] && in[j + sq]) ok = F[j + sq].lo == F[j].lo + A && F[j + sq].hi == F[j].hi + A, pairs++;
        if (!ok || pairs < sq) continue;
        /* the residues' fields from interior representatives */
        r->A = A;
        free(r->lo), free(r->hi);
        r->lo = malloc((size_t)sq * sizeof *r->lo), r->hi = malloc((size_t)sq * sizeof *r->hi);
        int all_res = 1;
        for (int64_t rr = 0; rr < sq; rr++) {
            int found = 0;
            for (int64_t j = rr; j < Q && !found; j += sq)
                if (in[j]) r->lo[rr] = F[j].lo - j / sq * A, r->hi[rr] = F[j].hi - j / sq * A, found = 1;
            all_res &= found;
        }
        rc = all_res ? 0 : 1;
        break;
    }
    free(in), free(F);
    return rc;
}

/* the valid outputs [jlo, jhi] of an interior tile of T input voxels along an axis (jlo > jhi: none) */
static void valid(const axres *r, int64_t T, int64_t *jlo, int64_t *jhi)
{
    const int64_t sq = r->A * r->num / r->den, Tq = T * r->num / r->den;
    *jlo = -1, *jhi = -2;
    if (r->untileable) {
        *jlo = 0, *jhi = Tq - 1;
        return;
    }
    for (int64_t j = 0; j < Tq; j++) {
        const int64_t q = j / sq, rr = j % sq;
        if (r->lo[rr] + q * r->A >= 0 && r->hi[rr] + q * r->A <= T - 1) {
            if (*jlo < 0) *jlo = j;
            *jhi = j;
        }
    }
}

typedef struct { axres ax[3]; int m; } field;

static int analyse(nt_net_fn net, void *ctx, nt_vol_opts *o, field *fd)
{
    const int ms[4] = {16, 32, 64, 128};
    memset(fd, 0, sizeof *fd);
    int m = 0;
    for (int a = 0; a < 3; a++) {
        const int64_t V = o->shape[a];
        int rc = -1;
        for (int mi = 0; mi < 4 && rc < 0; mi++) {
            const int mm = o->probe ? o->probe : m ? m : ms[mi];
            if (o->probe && mi) break;
            if (m && mi) break;
            for (int64_t P = 4 * (int64_t)mm; ; P *= 2) {
                int64_t pr[3] = {mm, mm, mm};
                pr[a] = P;
                const double t0 = now();
                rc = field_axis(net, ctx, o->cin, a, pr, &fd->ax[a]);
                if (o->verbose > 1)
                    fprintf(stderr, "nwc field: axis %d probe %lldx%lldx%lld: %s (%.2f s)\n", a, (long long)pr[0], (long long)pr[1], (long long)pr[2],
                            rc < 0 ? "the net does not build" : rc ? "too small" : "done", now() - t0);
                if (rc < 0) break;
                m = mm;
                if (rc == 0) break;
                if (P >= 2048 || P >= 4 * V) {   /* never clear of the borders: the axis is not tiled */
                    fd->ax[a].untileable = 1, fd->ax[a].A = fd->ax[a].den;
                    rc = 0;
                    break;
                }
            }
        }
        if (rc < 0) {
            fprintf(stderr, "nwc: nt_infer_volume: the net does not build at any probe size (%s)\n", nwc_fail_msg);
            return -1;
        }
    }
    fd->m = m;
    o->cout = fd->ax[0].cout;
    o->exact = !(fd->ax[0].glob || fd->ax[1].glob || fd->ax[2].glob);
    for (int a = 0; a < 3; a++) {
        const axres *r = &fd->ax[a];
        o->scale_num[a] = r->num, o->scale_den[a] = r->den, o->align[a] = r->A;
        o->halo_lo[a] = o->halo_hi[a] = 0;
        if (r->untileable) continue;
        const int64_t sq = r->A * r->num / r->den;
        for (int64_t rr = 0; rr < sq; rr++) {   /* the field's reach below / above the output's own position */
            const int64_t c0 = rr * r->den / r->num;
            if (c0 - r->lo[rr] > o->halo_lo[a]) o->halo_lo[a] = c0 - r->lo[rr];
            if (r->hi[rr] - c0 > o->halo_hi[a]) o->halo_hi[a] = r->hi[rr] - c0;
        }
    }
    return 0;
}

int nt_net_field(nt_net_fn net, void *ctx, nt_vol_opts *o)
{
    field fd;
    if (analyse(net, ctx, o, &fd)) return -1;
    for (int a = 0; a < 3; a++) free(fd.ax[a].lo), free(fd.ax[a].hi);
    return 0;
}

/* ======== tiles ======== */
/* the device memory of the net's program on a tile: arena (live ranges, no budget) and parameters */
static int64_t tile_bytes(nt_net_fn net, void *ctx, int cin, const int64_t T[3])
{
    float *zeros = calloc((size_t)(T[0] * T[1] * T[2] * cin), sizeof *zeros);
    nt x, y;
    if (build(net, ctx, cin, T, zeros, &x, &y)) return free(zeros), INT64_MAX;
    const int bk = nwc_backend() == BK_REF ? BK_CPU : nwc_backend(), kind = 0;
    nt_node *r = y;
    char *key = nwc_graph_key(1, &r, &kind, nullptr, bk);
    nwc_plan_nobudget = 1;
    jprog *p = nwc_lower(1, &r, &kind, nullptr, bk, key, 0);
    nwc_plan_nobudget = 0;
    const int64_t b = (int64_t)p->arena_bytes + nwc_persist_bytes();
    nwc_prog_free(p), free(key), free(zeros);
    nwc_step_abort();
    return b;
}

/* tile origins along an axis of V (padded) input voxels: tiles of T, the valid core [jlo, jhi] stepping by S */
static int64_t origins(int64_t V, int64_t T, int64_t S, int64_t *org)
{
    int64_t n = 0;
    if (T >= V) {
        org[n++] = 0;
        return n;
    }
    for (int64_t o = 0;; o += S) {
        if (o + T >= V) {
            org[n++] = V - T;
            break;
        }
        org[n++] = o;
    }
    return n;
}

typedef struct {
    nt_vol_opts *o;
    int64_t T[3], (*crop)[3];   /* tile origins, ntile of them */
    int64_t ntile;
    float *buf[2];
    int64_t ready[2];           /* the tile each buffer holds, -1 */
    int64_t next;               /* the tile the reader fills next */
    int stop, err;
    int emp[2];                 /* skip_below: the buffer's input is all <= below */
    pthread_mutex_t mu;
    pthread_cond_t cv;
} reader;

static void read_tile(reader *R, int64_t k, float *dst)
{
    const nt_vol_opts *o = R->o;
    const int64_t *org = R->crop[k], TV = R->T[0] * R->T[1] * R->T[2];
    for (int c = 0; c < o->cin; c++) {
        float *d = dst + c * TV;
        if (!o->arr && !o->src) {
            memset(d, 0, (size_t)TV * sizeof *d);
            continue;
        }
        if (o->arr) {
            const int64_t crop[6] = {o->box[0] + org[0], o->box[1] + org[1], o->box[2] + org[2], R->T[0], R->T[1], R->T[2]};
            if (nt_arr_read(o->arr[c], crop, NT_D_F32, d)) R->err = 1;
            continue;
        }
        for (int64_t z = 0; z < R->T[0]; z++)
            for (int64_t y = 0; y < R->T[1]; y++) {
                float *row = d + (z * R->T[1] + y) * R->T[2];
                const int64_t gz = org[0] + z, gy = org[1] + y;
                if (gz >= o->shape[0] || gy >= o->shape[1]) {
                    memset(row, 0, (size_t)R->T[2] * sizeof *row);
                    continue;
                }
                const int64_t nx = org[2] + R->T[2] <= o->shape[2] ? R->T[2] : o->shape[2] - org[2] > 0 ? o->shape[2] - org[2] : 0;
                memcpy(row, o->src + ((c * o->shape[0] + gz) * o->shape[1] + gy) * o->shape[2] + org[2], (size_t)nx * sizeof *row);
                memset(row + nx, 0, (size_t)(R->T[2] - nx) * sizeof *row);
            }
    }
}
static void *reader_main(void *arg)
{
    reader *R = arg;
    pthread_mutex_lock(&R->mu);
    while (!R->stop && R->next < R->ntile) {
        const int b = (int)(R->next & 1);
        if (R->ready[b] >= 0) {   /* still being used */
            pthread_cond_wait(&R->cv, &R->mu);
            continue;
        }
        const int64_t k = R->next++;
        pthread_mutex_unlock(&R->mu);
        read_tile(R, k, R->buf[b]);
        int e = 0;
        if (R->o->skip_below) {
            const float *v = R->buf[b], th = (float)R->o->below;
            const int64_t nv = R->T[0] * R->T[1] * R->T[2] * R->o->cin;
            e = 1;
            for (int64_t i = 0; i < nv && e; i++) e = !(v[i] > th);
        }
        pthread_mutex_lock(&R->mu);
        R->emp[b] = e;
        R->ready[b] = k;
        pthread_cond_broadcast(&R->cv);
    }
    pthread_mutex_unlock(&R->mu);
    return nullptr;
}

typedef struct {
    const float *y;
    float *acc, *wsum;
    const float *w[3];
    int64_t Tq[3], vlo[3], vhi[3], go[3], Vq[3];
    int cout;
} accjob;
static void acc_slice(void *ctx, int64_t z0, int64_t z1)
{
    const accjob *j = ctx;
    const int64_t TV = j->Tq[0] * j->Tq[1] * j->Tq[2], VV = j->Vq[0] * j->Vq[1] * j->Vq[2];
    for (int64_t z = j->vlo[0] + z0; z < j->vlo[0] + z1; z++)
        for (int64_t y = j->vlo[1]; y <= j->vhi[1]; y++) {
            const float wzy = j->w[0][z] * j->w[1][y];
            const int64_t g = ((j->go[0] + z) * j->Vq[1] + j->go[1] + y) * j->Vq[2] + j->go[2], t = (z * j->Tq[1] + y) * j->Tq[2];
            for (int64_t x = j->vlo[2]; x <= j->vhi[2]; x++) {
                const float w = wzy * j->w[2][x];
                j->wsum[g + x] += w;
                for (int c = 0; c < j->cout; c++) j->acc[c * VV + g + x] += w * j->y[c * TV + t + x];
            }
        }
}

int nt_zarr_write(const char *dir, const int64_t shape[3], const int64_t chunk[3], const float *data)
{
    if (mkdir(dir, 0755) && errno != EEXIST) return -1;
    char path[1200];
    snprintf(path, sizeof path, "%s/.zarray", dir);
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    fprintf(f, "{\"zarr_format\": 2, \"shape\": [%lld, %lld, %lld], \"chunks\": [%lld, %lld, %lld], \"dtype\": \"<f4\", \"compressor\": null, "
               "\"fill_value\": 0, \"order\": \"C\", \"filters\": null}\n",
            (long long)shape[0], (long long)shape[1], (long long)shape[2], (long long)chunk[0], (long long)chunk[1], (long long)chunk[2]);
    fclose(f);
    float *cb = malloc((size_t)(chunk[0] * chunk[1] * chunk[2]) * sizeof *cb);
    for (int64_t cz = 0; cz * chunk[0] < shape[0]; cz++)
        for (int64_t cy = 0; cy * chunk[1] < shape[1]; cy++)
            for (int64_t cx = 0; cx * chunk[2] < shape[2]; cx++) {
                for (int64_t z = 0; z < chunk[0]; z++)
                    for (int64_t y = 0; y < chunk[1]; y++)
                        for (int64_t x = 0; x < chunk[2]; x++) {
                            const int64_t gz = cz * chunk[0] + z, gy = cy * chunk[1] + y, gx = cx * chunk[2] + x;
                            cb[(z * chunk[1] + y) * chunk[2] + x] =
                                gz < shape[0] && gy < shape[1] && gx < shape[2] ? data[(gz * shape[1] + gy) * shape[2] + gx] : 0.0f;
                        }
                snprintf(path, sizeof path, "%s/%lld.%lld.%lld", dir, (long long)cz, (long long)cy, (long long)cx);
                int64_t nz = 0;   /* (an all-zero chunk is left unwritten: it reads as the fill value) */
                for (int64_t i = 0; i < chunk[0] * chunk[1] * chunk[2] && !nz; i++) nz = cb[i] != 0.0f;
                if (!nz) {
                    unlink(path);
                    continue;
                }
                if (!(f = fopen(path, "wb"))) return free(cb), -1;
                fwrite(cb, sizeof *cb, (size_t)(chunk[0] * chunk[1] * chunk[2]), f);
                fclose(f);
            }
    free(cb);
    return 0;
}

static int64_t default_vram(void)
{
    const int64_t b = nwc_vram_set_bytes();
    if (b) return b;
    if (nwc_backend() == BK_GPU) {
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        return (int64_t)((double)fr * 0.85) + nwc_persist_bytes();
    }
    return (int64_t)sysconf(_SC_PHYS_PAGES) * (int64_t)sysconf(_SC_PAGESIZE) / 4;
}

/* the tiles the occupancy mask (o->mask_zarr / o->mask) calls non-empty: run[k] for crop k; -1 on failure */
static int mask_tiles(const nt_vol_opts *o, const int64_t full[3], const int64_t T[3], int64_t (*crop)[3], int64_t n, uint8_t *run)
{
    int64_t Ms[3];
    uint8_t *M = nullptr;
    if (o->mask_zarr) {
        nt_arr *a = nt_arr_open(o->mask_zarr);
        if (!a) return fprintf(stderr, "nwc: nt_infer_volume: mask %s: %s\n", o->mask_zarr, nt_data_error()), -1;
        nt_arr_shape(a, Ms);
        M = malloc((size_t)(Ms[0] * Ms[1] * Ms[2]));
        const int64_t c[6] = {0, 0, 0, Ms[0], Ms[1], Ms[2]};
        const int rc = M ? nt_arr_read(a, c, NT_D_U8, M) : -1;
        nt_arr_close(a);
        if (rc) return free(M), fprintf(stderr, "nwc: nt_infer_volume: mask %s: %s\n", o->mask_zarr, nt_data_error()), -1;
    } else {
        memcpy(Ms, o->mask_shape, sizeof Ms);
        M = (uint8_t *)o->mask;
    }
    /* summed volume of the nonzeros: S[(z+1)(y+1)(x+1)] */
    const int64_t S1 = Ms[1] + 1, S2 = Ms[2] + 1;
    int64_t *S = calloc((size_t)((Ms[0] + 1) * S1 * S2), sizeof *S);
    for (int64_t z = 0; z < Ms[0]; z++)
        for (int64_t y = 0; y < Ms[1]; y++)
            for (int64_t x = 0; x < Ms[2]; x++)
                S[((z + 1) * S1 + y + 1) * S2 + x + 1] = (M[(z * Ms[1] + y) * Ms[2] + x] != 0) + S[(z * S1 + y + 1) * S2 + x + 1] + S[((z + 1) * S1 + y) * S2 + x + 1] +
                                                         S[((z + 1) * S1 + y + 1) * S2 + x] - S[(z * S1 + y) * S2 + x + 1] - S[(z * S1 + y + 1) * S2 + x] -
                                                         S[((z + 1) * S1 + y) * S2 + x] + S[(z * S1 + y) * S2 + x];
    if (o->mask_zarr) free(M);
    const int64_t d = o->mask_dilate < 0 ? 0 : o->mask_dilate ? o->mask_dilate : 1;
    int64_t f[3];
    for (int a = 0; a < 3; a++) f[a] = (full[a] + Ms[a] - 1) / Ms[a];
    for (int64_t k = 0; k < n; k++) {
        int64_t lo[3], hi[3];
        for (int a = 0; a < 3; a++) {
            const int64_t g = (o->arr ? o->box[a] : 0) + crop[k][a];
            lo[a] = g / f[a] - d, hi[a] = (g + T[a] - 1) / f[a] + d;
            if (lo[a] < 0) lo[a] = 0;
            if (hi[a] > Ms[a] - 1) hi[a] = Ms[a] - 1;
        }
        int64_t c = 0;
        if (lo[0] <= hi[0] && lo[1] <= hi[1] && lo[2] <= hi[2]) {
#define SV(z, y, x) S[((z) * S1 + (y)) * S2 + (x)]
            c = SV(hi[0] + 1, hi[1] + 1, hi[2] + 1) - SV(lo[0], hi[1] + 1, hi[2] + 1) - SV(hi[0] + 1, lo[1], hi[2] + 1) - SV(hi[0] + 1, hi[1] + 1, lo[2]) +
                SV(lo[0], lo[1], hi[2] + 1) + SV(lo[0], hi[1] + 1, lo[2]) + SV(hi[0] + 1, lo[1], lo[2]) - SV(lo[0], lo[1], lo[2]);
#undef SV
        }
        run[k] = c > 0;
    }
    free(S);
    return 0;
}

/* block sparsity: the tile's block mask (1 where a block of the input, grown by dil blocks, has a value > below), its active count */
static int64_t tile_blocks(const nt_vol_opts *o, const float *v, const int64_t T[3], const int64_t nb[3], float *m, uint8_t *raw)
{
    const int B = o->block;
    const float th = (float)o->below;
    const int64_t NB = nb[0] * nb[1] * nb[2];
    memset(raw, 0, (size_t)NB);
    for (int c = 0; c < o->cin; c++)
        for (int64_t z = 0; z < T[0]; z++)
            for (int64_t y = 0; y < T[1]; y++) {
                const float *r = v + ((c * T[0] + z) * T[1] + y) * T[2];
                uint8_t *q = raw + (z / B * nb[1] + y / B) * nb[2];
                for (int64_t x = 0; x < T[2]; x++)
                    if (r[x] > th) q[x / B] = 1;
            }
    const int64_t d = o->block_dilate < 0 ? 0 : o->block_dilate ? o->block_dilate : 1;
    int64_t na = 0;
    for (int64_t z = 0; z < nb[0]; z++)
        for (int64_t y = 0; y < nb[1]; y++)
            for (int64_t x = 0; x < nb[2]; x++) {
                int a = 0;
                for (int64_t i = z - d; i <= z + d && !a; i++)
                    for (int64_t j = y - d; j <= y + d && !a; j++)
                        for (int64_t l = x - d; l <= x + d && !a; l++)
                            if (i >= 0 && j >= 0 && l >= 0 && i < nb[0] && j < nb[1] && l < nb[2]) a = raw[(i * nb[1] + j) * nb[2] + l];
                m[(z * nb[1] + y) * nb[2] + x] = (float)a, na += a;
            }
    return na;
}

int nt_infer_volume(nt_net_fn net, void *ctx, nt_vol_opts *o)
{
    const double t0 = now();
    if (o->cin < 1) o->cin = 1;
    int64_t full[3];
    o->tiles_skipped = 0, o->block_frac = 0;
    if (o->arr) {
        nt_arr_shape(o->arr[0], full);
        for (int c = 1; c < o->cin; c++) {
            int64_t s[3];
            nt_arr_shape(o->arr[c], s);
            if (memcmp(s, full, sizeof s)) return fprintf(stderr, "nwc: nt_infer_volume: input arrays of different shapes\n"), -1;
        }
        for (int a = 0; a < 3; a++) o->shape[a] = o->box[3] ? o->box[3 + a] : full[a];
        if (!o->box[3]) memset(o->box, 0, sizeof o->box);
    } else if (!o->src && !o->plan_only) return fprintf(stderr, "nwc: nt_infer_volume: no input\n"), -1;
    if (!o->arr) memcpy(full, o->shape, sizeof full);
    field fd;
    if (analyse(net, ctx, o, &fd)) return -1;
    if (!o->exact && o->verbose) fprintf(stderr, "nwc: the net has statistics over its whole input (group norm?): tiles approximate it\n");
    /* the volume padded to the period; the largest tile that fits */
    int64_t V[3], Vq[3], T[3], jlo[3], jhi[3];
    for (int a = 0; a < 3; a++) {
        const int64_t A = fd.ax[a].A;
        V[a] = (o->shape[a] + A - 1) / A * A;
        Vq[a] = V[a] * fd.ax[a].num / fd.ax[a].den;
        o->out_shape[a] = o->shape[a] * fd.ax[a].num / fd.ax[a].den;
    }
    const int64_t vram = o->vram ? o->vram : default_vram();
    o->vram = vram;
    /* the smallest useful tile along each axis: its valid core at least a period */
    int64_t tmin[3];
    for (int a = 0; a < 3; a++) {
        const axres *r = &fd.ax[a];
        tmin[a] = r->untileable ? V[a] : r->A;
        while (tmin[a] < V[a]) {
            valid(r, tmin[a], &jlo[a], &jhi[a]);
            if (jhi[a] - jlo[a] + 1 >= r->A * r->num / r->den) break;
            tmin[a] += r->A;
        }
        if (tmin[a] > V[a]) tmin[a] = V[a];
    }
    int64_t smax = 0;
    for (int a = 0; a < 3; a++) smax = V[a] > smax ? V[a] : smax;
    int64_t smin = 0;
    for (int a = 0; a < 3; a++) smin = tmin[a] > smin ? tmin[a] : smin;
    if (o->tile[0] && o->tile[1] && o->tile[2]) {
        for (int a = 0; a < 3; a++) {
            const int64_t A = fd.ax[a].A;
            T[a] = (o->tile[a] + A - 1) / A * A;
            if (T[a] > V[a]) T[a] = V[a];
            if (T[a] < tmin[a]) T[a] = tmin[a];
        }
        o->peak_bytes = tile_bytes(net, ctx, o->cin, T);
    } else {
        /* binary search on the cube side s: T[a] = s rounded down to the period, at least the minimum, at most the volume */
        int64_t lo = smin, hi = smax, best = -1, bb = 0;
        int64_t Tb[3], tried[64][3], tb[64];
        int ntried = 0;
        while (lo <= hi) {
            const int64_t s = (lo + hi) / 2;
            int64_t Tt[3];
            for (int a = 0; a < 3; a++) {
                const int64_t A = fd.ax[a].A;
                Tt[a] = s / A * A;
                if (Tt[a] < tmin[a]) Tt[a] = tmin[a];
                if (Tt[a] > V[a]) Tt[a] = V[a];
            }
            int64_t b = -1;   /* (sides rounding to a tile already sized: not lowered again) */
            for (int i = 0; i < ntried; i++)
                if (!memcmp(tried[i], Tt, sizeof Tt)) b = tb[i];
            if (b < 0) {
                b = tile_bytes(net, ctx, o->cin, Tt);
                if (ntried < 64) memcpy(tried[ntried], Tt, sizeof Tt), tb[ntried++] = b;
            }
            if (o->verbose > 1) fprintf(stderr, "nwc tile: %lldx%lldx%lld: %.1f MB\n", (long long)Tt[0], (long long)Tt[1], (long long)Tt[2], b / 1e6);
            if (b <= vram) best = s, bb = b, memcpy(Tb, Tt, sizeof Tb), lo = s + 1;
            else hi = s - 1;
            int same = 1;   /* (beyond the volume along every axis: nothing bigger to try) */
            for (int a = 0; a < 3; a++) same &= Tt[a] == V[a];
            if (same && b <= vram) break;
        }
        if (best < 0) {
            fprintf(stderr, "nwc: nt_infer_volume: no tile fits %.1f MB (the smallest needs more)\n", vram / 1e6);
            for (int a = 0; a < 3; a++) free(fd.ax[a].lo), free(fd.ax[a].hi);
            return -1;
        }
        memcpy(T, Tb, sizeof T), o->peak_bytes = bb;
    }
    /* origins */
    int64_t *org[3], no[3], Tq[3];
    for (int a = 0; a < 3; a++) {
        const axres *r = &fd.ax[a];
        Tq[a] = T[a] * r->num / r->den;
        valid(r, T[a], &jlo[a], &jhi[a]);
        o->valid_lo[a] = jlo[a], o->valid_hi[a] = jhi[a];
        int64_t S = (int64_t)((double)(jhi[a] - jlo[a] + 1) * (1 - o->overlap)) * r->den / r->num / r->A * r->A;
        if (S < r->A) S = r->A;
        org[a] = malloc((size_t)(V[a] / r->A + 2) * sizeof *org[a]);
        no[a] = origins(V[a], T[a], S, org[a]);
        o->tile_used[a] = T[a];
    }
    o->ntiles = no[0] * no[1] * no[2];
    if (o->verbose)
        fprintf(stderr, "nwc tile: field halo %lld/%lld %lld/%lld %lld/%lld, period %lld %lld %lld%s; tile %lldx%lldx%lld (%.1f MB of %.1f), %lld tiles\n",
                (long long)o->halo_lo[0], (long long)o->halo_hi[0], (long long)o->halo_lo[1], (long long)o->halo_hi[1], (long long)o->halo_lo[2],
                (long long)o->halo_hi[2], (long long)o->align[0], (long long)o->align[1], (long long)o->align[2], o->exact ? "" : " (statistics: approximate)",
                (long long)T[0], (long long)T[1], (long long)T[2], o->peak_bytes / 1e6, vram / 1e6, (long long)o->ntiles);
    /* weights per axis over a tile's outputs */
    float *w[3];
    for (int a = 0; a < 3; a++) {
        w[a] = malloc((size_t)Tq[a] * sizeof *w[a]);
        const double sg = (o->sigma > 0 ? o->sigma : 0.125) * (double)Tq[a], cc = (Tq[a] - 1) / 2.0;
        for (int64_t j = 0; j < Tq[a]; j++)
            w[a][j] = o->blend == NT_BLEND_GAUSS ? (float)fmax(exp(-(j - cc) * (j - cc) / (2 * sg * sg)), 1e-4) : 1.0f;
    }
    const int64_t VV = Vq[0] * Vq[1] * Vq[2], TV = T[0] * T[1] * T[2], TQ = Tq[0] * Tq[1] * Tq[2];
    float *acc = calloc((size_t)(VV * o->cout), sizeof *acc), *wsum = calloc((size_t)VV, sizeof *wsum);
    float *ybuf = malloc((size_t)(TQ * o->cout) * sizeof *ybuf);
    if (!acc || !wsum || !ybuf) {
        fprintf(stderr, "nwc: nt_infer_volume: out of host memory\n");
        return -1;
    }
    reader R = {.o = o, .ntile = o->ntiles, .ready = {-1, -1}};
    memcpy(R.T, T, sizeof T);
    R.crop = malloc((size_t)o->ntiles * sizeof *R.crop);
    for (int64_t k = 0, i = 0; i < no[0]; i++)
        for (int64_t j = 0; j < no[1]; j++)
            for (int64_t l = 0; l < no[2]; l++, k++) R.crop[k][0] = org[0][i], R.crop[k][1] = org[1][j], R.crop[k][2] = org[2][l];
    /* sparsity: the tiles the mask calls empty are neither read nor run; the rest go to the reader */
    int64_t (*skip)[3] = nullptr, nskip = 0;
    if (!o->plan_only && (o->mask_zarr || o->mask)) {
        uint8_t *run = malloc((size_t)o->ntiles);
        if (mask_tiles(o, full, T, R.crop, o->ntiles, run)) return free(run), -1;
        skip = malloc((size_t)o->ntiles * sizeof *skip);
        int64_t na = 0;
        for (int64_t k = 0; k < o->ntiles; k++)
            if (run[k]) memmove(R.crop[na++], R.crop[k], sizeof *R.crop);
            else memcpy(skip[nskip++], R.crop[k], sizeof *skip);
        free(run);
        R.ntile = na;
        if (o->verbose) fprintf(stderr, "nwc tile: the mask skips %lld of %lld tiles\n", (long long)nskip, (long long)o->ntiles);
    }
    /* what a skipped tile (or an inactive block) outputs: 0, or the net on a tile of zeros */
    float *y0 = nullptr;
    const int sparse = !o->plan_only && (o->mask_zarr || o->mask || o->skip_below || o->block > 0);
    if (sparse) {
        y0 = calloc((size_t)(TQ * o->cout), sizeof *y0);
        if (o->empty == NT_EMPTY_NET) {
            float *z = calloc((size_t)(TV * o->cin), sizeof *z);
            nt_step_begin();
            nt_out(net(ctx, nt_input(NT_F32, 5, (int64_t[]){1, o->cin, T[0], T[1], T[2]}, z)), y0);
            nt_step_end();
            free(z);
        }
    }
    int64_t nb[3] = {0}, NB = 0, nact = 0, nblk = 0;
    float *bm = nullptr;
    uint8_t *braw = nullptr;
    if (!o->plan_only && o->block > 0) {
        for (int a = 0; a < 3; a++) nb[a] = (T[a] + o->block - 1) / o->block;
        NB = nb[0] * nb[1] * nb[2], bm = malloc((size_t)NB * sizeof *bm), braw = malloc((size_t)NB);
    }
    R.buf[0] = malloc((size_t)(TV * o->cin) * sizeof(float)), R.buf[1] = malloc((size_t)(TV * o->cin) * sizeof(float));
    pthread_mutex_init(&R.mu, nullptr), pthread_cond_init(&R.cv, nullptr);
    pthread_t th;
    pthread_create(&th, nullptr, reader_main, &R);
    o->analyse_s = now() - t0;
    double tf = now(), t1 = tf;
#define ACCUM(cr, yv)                                                                                                       \
    do {                                                                                                                    \
        accjob J = {.y = (yv), .acc = acc, .wsum = wsum, .cout = o->cout};                                                  \
        for (int a = 0; a < 3; a++) {                                                                                       \
            const axres *r = &fd.ax[a];                                                                                     \
            const int64_t og = (cr)[a];                                                                                     \
            J.w[a] = w[a], J.Tq[a] = Tq[a], J.Vq[a] = Vq[a], J.go[a] = og * r->num / r->den;                                \
            J.vlo[a] = og == 0 ? 0 : jlo[a];                                                                                \
            J.vhi[a] = og + T[a] >= V[a] ? Tq[a] - 1 : jhi[a];                                                              \
        }                                                                                                                   \
        nwc_pfor(J.vhi[0] - J.vlo[0] + 1, 1, acc_slice, &J);                                                                \
    } while (0)
    for (int64_t k = 0; k < R.ntile; k++) {
        const int b = (int)(k & 1);
        pthread_mutex_lock(&R.mu);
        while (R.ready[b] != k) pthread_cond_wait(&R.cv, &R.mu);
        const int emp = R.emp[b];
        pthread_mutex_unlock(&R.mu);
        if (emp && !o->plan_only) {   /* skip_below: nothing above the threshold */
            pthread_mutex_lock(&R.mu);
            R.ready[b] = -1;
            pthread_cond_broadcast(&R.cv);
            pthread_mutex_unlock(&R.mu);
            o->tiles_skipped++;
            ACCUM(R.crop[k], y0);
            continue;
        }
        int64_t na = NB;
        if (bm) na = tile_blocks(o, R.buf[b], T, nb, bm, braw), nact += na, nblk += NB;
        nt_step_begin();
        nt x = nt_input(NT_F32, 5, (int64_t[]){1, o->cin, T[0], T[1], T[2]}, R.buf[b]);   /* (copied: the buffer is free again) */
        pthread_mutex_lock(&R.mu);
        R.ready[b] = -1;
        pthread_cond_broadcast(&R.cv);
        pthread_mutex_unlock(&R.mu);
        if (bm && na < NB) nt_sparse_begin(nt_input(NT_F32, 5, (int64_t[]){1, 1, nb[0], nb[1], nb[2]}, bm), o->block, T);
        nt y = net(ctx, x);
        nt_sparse_end();
        nt_out(y, ybuf);
        nt_step_end();
        if (bm && na < NB)   /* the outputs of inactive blocks (at the output's resolution, through the scale) as a skipped tile's */
            for (int64_t z = 0; z < Tq[0]; z++)
                for (int64_t yy = 0; yy < Tq[1]; yy++)
                    for (int64_t xx = 0; xx < Tq[2]; xx++) {
                        const int64_t iz = z * fd.ax[0].den / fd.ax[0].num / o->block, iy = yy * fd.ax[1].den / fd.ax[1].num / o->block,
                                      ix = xx * fd.ax[2].den / fd.ax[2].num / o->block;
                        if (bm[(iz * nb[1] + iy) * nb[2] + ix] != 0.f) continue;
                        const int64_t q = (z * Tq[1] + yy) * Tq[2] + xx;
                        for (int c = 0; c < o->cout; c++) ybuf[c * TQ + q] = y0[c * TQ + q];
                    }
        ACCUM(R.crop[k], ybuf);
        if (k == 0) t1 = now(), o->first_s = t1 - tf;
        if (o->plan_only) {   /* the tile program is compiled (and recorded): stop the reader and return */
            pthread_mutex_lock(&R.mu);
            R.stop = 1;
            pthread_cond_broadcast(&R.cv);
            pthread_mutex_unlock(&R.mu);
            break;
        }
    }
    pthread_join(th, nullptr);
    for (int64_t k = 0; k < nskip; k++) ACCUM(skip[k], y0);
    o->tiles_skipped += nskip;
    if (nblk) o->block_frac = (double)nact / (double)nblk;
    free(skip), free(y0), free(bm), free(braw);
#undef ACCUM
    if (o->plan_only) {
        pthread_mutex_destroy(&R.mu), pthread_cond_destroy(&R.cv);
        free(R.buf[0]), free(R.buf[1]), free(R.crop), free(acc), free(wsum), free(ybuf);
        for (int a = 0; a < 3; a++) free(org[a]), free(w[a]), free(fd.ax[a].lo), free(fd.ax[a].hi);
        return 0;
    }
    o->seconds = now() - t1;
    const double vox = (double)o->shape[0] * o->shape[1] * o->shape[2];
    o->voxels_per_s = o->ntiles > 1 && o->seconds > 0 ? vox * (double)(o->ntiles - 1) / (double)o->ntiles / o->seconds : vox / o->first_s;
    int rc = R.err ? -1 : 0;
    if (R.err) fprintf(stderr, "nwc: nt_infer_volume: reading the input: %s\n", nt_data_error());
    /* normalise into the output */
    const int64_t OV = o->out_shape[0] * o->out_shape[1] * o->out_shape[2];
    float *out = o->dst ? o->dst : malloc((size_t)(OV * o->cout) * sizeof *out);
    for (int c = 0; c < o->cout; c++)
        for (int64_t z = 0; z < o->out_shape[0]; z++)
            for (int64_t y = 0; y < o->out_shape[1]; y++)
                for (int64_t x = 0; x < o->out_shape[2]; x++) {
                    const int64_t g = (z * Vq[1] + y) * Vq[2] + x;
                    out[((c * o->out_shape[0] + z) * o->out_shape[1] + y) * o->out_shape[2] + x] = wsum[g] > 0 ? acc[c * VV + g] / wsum[g] : NAN;
                }
    if (o->dst_zarr) {
        mkdir(o->dst_zarr, 0755);
        const int64_t ch[3] = {64, 64, 64};
        for (int c = 0; c < o->cout && !rc; c++) {
            char p[1100];
            snprintf(p, sizeof p, "%s/%d", o->dst_zarr, c);
            if (nt_zarr_write(p, o->out_shape, ch, out + c * OV)) rc = -1, fprintf(stderr, "nwc: nt_infer_volume: cannot write %s\n", p);
        }
    }
    if (!o->dst) free(out);
    o->total_s = now() - t0;
    if (o->verbose)
        fprintf(stderr, "nwc tile: %lld tiles (%lld skipped%s): analysis + tile choice %.2f s, first tile %.2f s, the rest %.2f s: %.3g voxels/s; in all %.2f s\n",
                (long long)o->ntiles, (long long)o->tiles_skipped, o->block > 0 ? ", block-sparse" : "", o->analyse_s, o->first_s, o->seconds,
                o->voxels_per_s, o->total_s);
    pthread_mutex_destroy(&R.mu), pthread_cond_destroy(&R.cv);
    free(R.buf[0]), free(R.buf[1]), free(R.crop), free(acc), free(wsum), free(ybuf);
    for (int a = 0; a < 3; a++) free(org[a]), free(w[a]), free(fd.ax[a].lo), free(fd.ax[a].hi);
    return rc;
}
