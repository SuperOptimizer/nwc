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

   Tiles: the largest (cube, clamped to the volume; for `batch` tiles a step) whose lowered program (plan.c's arena) and
   parameters fit the budget; along an axis the origins step by the valid core (less any overlap), the last tile flush with the
   volume's end. With an occupancy mask the tiles run are the grid's non-empty ones (a compacted list). A reader thread gathers the tiles' inputs, `batch` at a time,
   into contiguous [B][cin][T] buffers some batches ahead (a zarr read decodes its chunks on several threads through the array's
   cache); the device runs a batch while a writer thread scatters the previous one's outputs: written in place (store mode, an
   exact net under constant blending: every tile keeping an output computes the same value) or accumulated with weights (1 or a
   gaussian about the tile's centre) over each tile's valid region and divided by the weight sum. */
#include <float.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <setjmp.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include "jit.h"
#include "joint.h"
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
static const double *cexpd(actx *c, nt_node *t, int64_t *st)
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
        const nt_node *a = t->in[0];
        const int r = t->rank;
        const int64_t M = t->shape[r - 2], N = t->shape[r - 1], K = a->shape[r - 1], nb = n / (M * N);
        int64_t sa[NT_MAXDIM], sb[NT_MAXDIM];
        const double *ca = A ? nullptr : cexpd(c, t->in[0], sa), *cb = B ? nullptr : cexpd(c, t->in[1], sb);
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
    int64_t win;                 /* window mode (opts.halo): the valid core is the tile less win output voxels at each side */
} axres;

/* build the net on x [batch][cin][probe]; 0, or -1 if the net does not take that size */
static int buildb(nt_net_fn net, void *ctx, int64_t batch, int cin, const int64_t pr[3], float *zeros, nt *x, nt *y)
{
    jmp_buf jb;
    nt_step_begin();
    if (setjmp(jb)) {
        nwc_fail_jmp = nullptr;
        nwc_step_abort();
        return -1;
    }
    nwc_fail_jmp = &jb;
    *x = nt_input(NT_F32, 5, (int64_t[]){batch, cin, pr[0], pr[1], pr[2]}, zeros);
    *y = net(ctx, *x);
    nwc_fail_jmp = nullptr;
    if (nt_rank(*y) != 5 || nt_dim(*y, 0) != batch) {
        nwc_step_abort();
        fprintf(stderr, "nwc: nt_infer_volume: the net's output is not [N][C][d][h][w] for an input [N][cin][d][h][w]\n");
        return -1;
    }
    return 0;
}
static int build(nt_net_fn net, void *ctx, int cin, const int64_t pr[3], float *zeros, nt *x, nt *y) { return buildb(net, ctx, 1, cin, pr, zeros, x, y); }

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
    if (r->win) {
        *jlo = r->win, *jhi = Tq - 1 - r->win;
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

typedef struct { axres ax[3]; int m; int64_t small[3]; } field;   /* small: per axis the longest probe found too small (analyse) */

/* window mode (opts.halo > 0): no field analysis; the net built once on a probe of 2 periods (at least 32) gives the scale and
   the output channels; the valid core is the tile less halo input voxels (in output voxels, rounded up) at each side */
static int analyse_window(nt_net_fn net, void *ctx, nt_vol_opts *o, field *fd)
{
    const int64_t A = o->period > 0 ? o->period : 32, P = 2 * A > 32 ? 2 * A : 32;
    const int64_t pr[3] = {P, P, P};
    float *zeros = calloc((size_t)(P * P * P * o->cin), sizeof *zeros);
    nt x, y;
    if (build(net, ctx, o->cin, pr, zeros, &x, &y)) return free(zeros), fprintf(stderr, "nwc: nt_infer_volume: the net does not build at %lld^3\n", (long long)P), -1;
    for (int a = 0; a < 3; a++) {
        axres *r = &fd->ax[a];
        const int64_t Q = nt_dim(y, 2 + a);
        int64_t g = P, h = Q;
        while (h) { const int64_t t = g % h; g = h, h = t; }
        r->num = Q / g, r->den = P / g, r->cout = (int)nt_dim(y, 1), r->P = P, r->Q = Q;
        r->A = (A + r->den - 1) / r->den * r->den;
        r->win = (o->halo * r->num + r->den - 1) / r->den;
        o->scale_num[a] = r->num, o->scale_den[a] = r->den, o->align[a] = r->A, o->halo_lo[a] = o->halo_hi[a] = o->halo;
    }
    nwc_step_abort();
    free(zeros);
    o->cout = fd->ax[0].cout, o->exact = 0;
    return 0;
}

static int analyse_net(nt_net_fn net, void *ctx, nt_vol_opts *o, field *fd)
{
    const int ms[4] = {16, 32, 64, 128};
    memset(fd, 0, sizeof *fd);
    if (o->halo > 0) return analyse_window(net, ctx, o, fd);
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
                if (P > fd->small[a]) fd->small[a] = P;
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

/* the graph's structure on a small probe, a hash: ops, types, shapes, attributes and wiring (step nodes by their place in the step,
   persistent ones by identity; parameter values left out: the field does not depend on them). 0: the net does not build there */
static uint64_t net_print(nt_net_fn net, void *ctx, int cin)
{
    const int64_t pr[3] = {64, 16, 16};
    float *zeros = calloc((size_t)(pr[0] * pr[1] * pr[2] * cin), sizeof *zeros);
    nt x, y;
    if (!zeros || build(net, ctx, cin, pr, zeros, &x, &y)) return free(zeros), 0;
    int n;
    nt_node **all = collect(y, &n);
    uint64_t hs = 0xcbf29ce484222325ull;
    #define FP_MIX(v) (hs = (hs ^ (uint64_t)(v)) * 0x100000001b3ull)
    const uint64_t id0 = x->id;
    #define FP_REF(q) FP_MIX((q)->kind == NODE_PERSIST ? (uint64_t)(uintptr_t)(q) : (q)->id - id0 + 1)
    for (int i = 0; i < n; i++) {
        const nt_node *q = all[i];
        FP_REF(q), FP_MIX(q->op), FP_MIX(q->dt), FP_MIX(q->rank), FP_MIX(q->nin), FP_MIX(q->kind);
        for (int k = 0; k < q->rank; k++) FP_MIX(q->shape[k]);
        for (int k = 0; k < NT_MAXDIM; k++) FP_MIX(q->a[k]), FP_MIX(q->b[k]);
        for (int k = 0; k < 11; k++) FP_MIX(q->cv[k]);
        uint64_t cb;
        memcpy(&cb, &q->c, sizeof cb), FP_MIX(cb);
        for (int k = 0; k < q->nin; k++) FP_REF(q->in[k]);
    }
    #undef FP_REF
    #undef FP_MIX
    free(all), free(zeros);
    nwc_step_abort();
    return hs ? hs : 1;
}

/* the field analysis (about a second for a U-Net) reused across calls on the same net: a volume run block by block (examples/n2i:
   24 blocks for 128 full slices of PHerc0306B, 24 s of 76) analyses once. Reused when the net's structure (net_print), the input
   channels and the probe options match, and the shape either matches or leaves the analysis unchanged (no axis untiled, every
   probe found too small still under 4x the axis). NWC_FIELD_CACHE=0: analysed every call */
static struct { int on; nt_net_fn net; void *ctx; int cin, probe; uint64_t fp; int64_t shape[3]; field fd; nt_vol_opts out; } fcache;
static void field_copy(field *d, const field *s)
{
    *d = *s;
    for (int a = 0; a < 3; a++) {
        const axres *r = &s->ax[a];
        const int64_t sq = r->lo ? r->A * r->num / r->den : 0;
        d->ax[a].lo = r->lo ? memcpy(malloc((size_t)sq * sizeof *r->lo), r->lo, (size_t)sq * sizeof *r->lo) : nullptr;
        d->ax[a].hi = r->hi ? memcpy(malloc((size_t)sq * sizeof *r->hi), r->hi, (size_t)sq * sizeof *r->hi) : nullptr;
    }
}
static int analyse(nt_net_fn net, void *ctx, nt_vol_opts *o, field *fd)
{
    if (o->halo > 0 || (getenv("NWC_FIELD_CACHE") && !strcmp(getenv("NWC_FIELD_CACHE"), "0"))) return analyse_net(net, ctx, o, fd);
    const uint64_t fp = net_print(net, ctx, o->cin);
    if (fp && fcache.on && fcache.net == net && fcache.ctx == ctx && fcache.cin == o->cin && fcache.probe == o->probe && fcache.fp == fp) {
        int ok = !memcmp(fcache.shape, o->shape, sizeof fcache.shape), same = 1;
        for (int a = 0; a < 3; a++) same &= !fcache.fd.ax[a].untileable && 4 * o->shape[a] > fcache.fd.small[a];
        if (ok || same) {
            field_copy(fd, &fcache.fd);
            o->cout = fcache.out.cout, o->exact = fcache.out.exact;
            memcpy(o->scale_num, fcache.out.scale_num, sizeof o->scale_num), memcpy(o->scale_den, fcache.out.scale_den, sizeof o->scale_den);
            memcpy(o->align, fcache.out.align, sizeof o->align);
            memcpy(o->halo_lo, fcache.out.halo_lo, sizeof o->halo_lo), memcpy(o->halo_hi, fcache.out.halo_hi, sizeof o->halo_hi);
            return 0;
        }
    }
    if (analyse_net(net, ctx, o, fd)) return -1;
    if (fp) {
        if (fcache.on)
            for (int a = 0; a < 3; a++) free(fcache.fd.ax[a].lo), free(fcache.fd.ax[a].hi);
        fcache.on = 1, fcache.net = net, fcache.ctx = ctx, fcache.cin = o->cin, fcache.probe = o->probe, fcache.fp = fp;
        memcpy(fcache.shape, o->shape, sizeof fcache.shape), field_copy(&fcache.fd, fd), fcache.out = *o;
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
static int64_t tile_bytes(nt_net_fn net, void *ctx, int cin, const int64_t T[3], int64_t B)
{
    float *zeros = calloc((size_t)(T[0] * T[1] * T[2] * cin * B), sizeof *zeros);
    nt x, y;
    if (buildb(net, ctx, B, cin, T, zeros, &x, &y)) return free(zeros), INT64_MAX;
    const int bk = nwc_backend() == BK_REF ? BK_CPU : nwc_backend(), kind = 0;
    nt_node *r = y, **rr = &r, **own = nullptr;
    /* the graph as the step will lower it (graph.c nwc_step_end): rewritten under NWC_GRAPHOPT, each site's format under NWC_PREC
       (auto, the GPU default, included: without it a 128 x 512 x 1464 tile of a 3-level U-Net was sized at 15.8 GB and planned at
       18.8 GB in a 15.8 GB budget) */
    if (nwc_graphopt_mode() && !nwc_joint_on()) own = nwc_graphopt_roots(1, rr, &kind, nullptr), rr = own;
    if (nwc_prec_on() && !nwc_joint_on()) {
        nt_node **q = nwc_prec_roots(1, rr, &kind, nullptr);
        free(own), own = q, rr = q;
    }
    char *key = nwc_graph_key(1, rr, &kind, nullptr, bk);
    nwc_plan_nobudget = 1;
    jprog *p = nwc_lower(1, rr, &kind, nullptr, bk, key, 0);
    nwc_plan_nobudget = 0;
    const int64_t b = (int64_t)p->arena_bytes + nwc_persist_bytes();
    nwc_prog_free(p), free(key), free(zeros), free(own);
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

/* ---- the coarse occupancy mask: a summed volume of its nonzeros (any box's count in O(1)) ---- */
typedef struct {
    int64_t Ms[3], f[3], S1, S2;   /* mask shape; input voxels a mask voxel covers */
    int64_t *S;
} occ;
static int occ_load(const nt_vol_opts *o, const int64_t full[3], occ *m)
{
    uint8_t *M = nullptr;
    if (o->mask_zarr) {
        nt_arr *a = nt_arr_open(o->mask_zarr);
        if (!a) return fprintf(stderr, "nwc: nt_infer_volume: mask %s: %s\n", o->mask_zarr, nt_data_error()), -1;
        nt_arr_shape(a, m->Ms);
        M = malloc((size_t)(m->Ms[0] * m->Ms[1] * m->Ms[2]) + 1);
        const int64_t c[6] = {0, 0, 0, m->Ms[0], m->Ms[1], m->Ms[2]};
        const int rc = M ? nt_arr_read(a, c, NT_D_U8, M) : -1;
        nt_arr_close(a);
        if (rc) return free(M), fprintf(stderr, "nwc: nt_infer_volume: mask %s: %s\n", o->mask_zarr, nt_data_error()), -1;
    } else {
        memcpy(m->Ms, o->mask_shape, sizeof m->Ms);
        M = (uint8_t *)o->mask;
    }
    const int64_t *Ms = m->Ms, S1 = Ms[1] + 1, S2 = Ms[2] + 1;
    int64_t *S = calloc((size_t)((Ms[0] + 1) * S1 * S2), sizeof *S);
    for (int64_t z = 0; z < Ms[0]; z++)
        for (int64_t y = 0; y < Ms[1]; y++)
            for (int64_t x = 0; x < Ms[2]; x++)
                S[((z + 1) * S1 + y + 1) * S2 + x + 1] = (M[(z * Ms[1] + y) * Ms[2] + x] != 0) + S[(z * S1 + y + 1) * S2 + x + 1] + S[((z + 1) * S1 + y) * S2 + x + 1] +
                                                         S[((z + 1) * S1 + y + 1) * S2 + x] - S[(z * S1 + y) * S2 + x + 1] - S[(z * S1 + y + 1) * S2 + x] -
                                                         S[((z + 1) * S1 + y) * S2 + x] + S[(z * S1 + y) * S2 + x];
    if (o->mask_zarr) free(M);
    for (int a = 0; a < 3; a++) m->f[a] = (full[a] + Ms[a] - 1) / (Ms[a] ? Ms[a] : 1);
    m->S = S, m->S1 = S1, m->S2 = S2;
    return 0;
}
/* nonzeros in the coarse box [lo, hi] (inclusive, clipped to the mask) */
static int64_t occ_box(const occ *m, const int64_t lo_[3], const int64_t hi_[3])
{
    int64_t lo[3], hi[3];
    for (int a = 0; a < 3; a++) {
        lo[a] = lo_[a] < 0 ? 0 : lo_[a], hi[a] = hi_[a] > m->Ms[a] - 1 ? m->Ms[a] - 1 : hi_[a];
        if (lo[a] > hi[a]) return 0;
    }
#define SV(z, y, x) m->S[((z) * m->S1 + (y)) * m->S2 + (x)]
    return SV(hi[0] + 1, hi[1] + 1, hi[2] + 1) - SV(lo[0], hi[1] + 1, hi[2] + 1) - SV(hi[0] + 1, lo[1], hi[2] + 1) - SV(hi[0] + 1, hi[1] + 1, lo[2]) +
           SV(lo[0], lo[1], hi[2] + 1) + SV(lo[0], hi[1] + 1, lo[2]) + SV(hi[0] + 1, lo[1], lo[2]) - SV(lo[0], lo[1], lo[2]);
#undef SV
}
static int64_t mask_dil(const nt_vol_opts *o) { return o->mask_dilate < 0 ? 0 : o->mask_dilate ? o->mask_dilate : 1; }

/* grid tiles the mask calls non-empty (their whole input meets a nonzero of the dilated mask): run[k] for crop k */
static void mask_tiles(const nt_vol_opts *o, const occ *m, const int64_t T[3], int64_t (*crop)[3], int64_t n, uint8_t *run)
{
    const int64_t d = mask_dil(o);
    for (int64_t k = 0; k < n; k++) {
        int64_t lo[3], hi[3];
        for (int a = 0; a < 3; a++) {
            const int64_t g = (o->arr ? o->box[a] : 0) + crop[k][a];
            lo[a] = g / m->f[a] - d, hi[a] = (g + T[a] - 1) / m->f[a] + d;
        }
        run[k] = occ_box(m, lo, hi) > 0;
    }
}

/* ---- the reader: tiles of the run list read (a zarr read decodes its chunks on several threads, through the array's cache)
   and gathered B at a time into a batch buffer [B][cin][T]; tiles skip_below finds empty take no place. NSLOT batches ahead. */
enum { NSLOT = 3 };
typedef struct {
    nt_vol_opts *o;
    int64_t T[3], (*crop)[3];   /* the run list */
    int64_t ntile, B;
    void *buf[NSLOT];           /* (f32, or u8: src_u8) */
    int64_t *tl[NSLOT];         /* the run-list index of each tile in the batch */
    int nt[NSLOT], state[NSLOT];   /* tiles in the batch; 0 free, 1 filling, 2 ready */
    uint8_t *empty;             /* per run-list tile: skip_below found it empty */
    int64_t filled, taken;      /* batches published / taken */
    int done, stop, err;
    double read_s;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} reader;

static void read_tile_u8(reader *R, int64_t k, uint8_t *dst)
{
    const nt_vol_opts *o = R->o;
    const int64_t *org = R->crop[k], TV = R->T[0] * R->T[1] * R->T[2];
    for (int c = 0; c < o->cin; c++)
        for (int64_t z = 0; z < R->T[0]; z++)
            for (int64_t y = 0; y < R->T[1]; y++) {
                uint8_t *row = dst + c * TV + (z * R->T[1] + y) * R->T[2];
                const int64_t gz = org[0] + z, gy = org[1] + y;
                if (gz >= o->shape[0] || gy >= o->shape[1]) {
                    memset(row, 0, (size_t)R->T[2]);
                    continue;
                }
                const int64_t nx = org[2] + R->T[2] <= o->shape[2] ? R->T[2] : o->shape[2] - org[2] > 0 ? o->shape[2] - org[2] : 0;
                memcpy(row, o->src_u8 + ((c * o->shape[0] + gz) * o->shape[1] + gy) * o->shape[2] + org[2], (size_t)nx);
                memset(row + nx, 0, (size_t)(R->T[2] - nx));
            }
}
static void read_tile(reader *R, int64_t k, void *dst0)
{
    if (R->o->src_u8) {
        read_tile_u8(R, k, dst0);
        return;
    }
    float *dst = dst0;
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
    const int64_t TV = R->T[0] * R->T[1] * R->T[2] * R->o->cin;
    int s = -1, p = 0;
    for (int64_t k = 0; k < R->ntile; k++) {
        if (s < 0) {
            pthread_mutex_lock(&R->mu);
            s = (int)(R->filled % NSLOT);
            while (!R->stop && R->state[s]) pthread_cond_wait(&R->cv, &R->mu);
            if (R->stop) {
                pthread_mutex_unlock(&R->mu);
                return nullptr;
            }
            R->state[s] = 1, p = 0;
            pthread_mutex_unlock(&R->mu);
        }
        const int u8 = R->o->src_u8 != nullptr;
        void *dst = (char *)R->buf[s] + (size_t)(p * TV) * (u8 ? 1 : sizeof(float));
        const double t0 = now();
        read_tile(R, k, dst);
        R->read_s += now() - t0;
        if (R->o->skip_below) {
            const float th = (float)R->o->below;
            int e = 1;
            if (u8)
                for (int64_t i = 0; i < TV && e; i++) e = !((float)((const uint8_t *)dst)[i] > th);
            else
                for (int64_t i = 0; i < TV && e; i++) e = !(((const float *)dst)[i] > th);
            if (e) {
                R->empty[k] = 1;
                continue;
            }
        }
        R->tl[s][p++] = k;
        if (p == R->B || k == R->ntile - 1) {
            if (p < R->B) {
                const size_t es = R->o->src_u8 ? 1 : sizeof(float);
                memset((char *)R->buf[s] + (size_t)(p * TV) * es, 0, (size_t)((R->B - p) * TV) * es);
            }
            pthread_mutex_lock(&R->mu);
            R->nt[s] = p, R->state[s] = 2, R->filled++, s = -1;
            pthread_cond_broadcast(&R->cv);
            pthread_mutex_unlock(&R->mu);
        }
    }
    pthread_mutex_lock(&R->mu);
    if (s >= 0) {   /* (the last tiles were all empty: an empty batch) */
        R->nt[s] = 0, R->state[s] = 2, R->filled++;
    }
    R->done = 1;
    pthread_cond_broadcast(&R->cv);
    pthread_mutex_unlock(&R->mu);
    return nullptr;
}

/* dst_u8's level of an output y: the host rule (uint8_t)clamp((y - lo) / k + 0.5) in IEEE single (a true divide) */
static uint8_t u8_level(float y, float lo, float k)
{
    const float q = (y - lo) / k + 0.5f;
    return (uint8_t)(q < 0 ? 0 : q > 255 ? 255 : q);
}
static uint32_t f2o(float f)   /* (floats in order as unsigned keys) */
{
    uint32_t u;
    memcpy(&u, &f, 4);
    return u >> 31 ? ~u : u | 0x80000000u;
}
static float o2f(uint32_t u)
{
    u = u >> 31 ? u & 0x7fffffffu : ~u;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
/* its thresholds: tab[l] the least float whose level is l or more (l 1..255; tab[0] -FLT_MAX, tab[256] FLT_MAX), by bisection over
   the floats with the host rule itself - the device takes an approximate quotient's level and corrects it by these (exact: the
   rule is monotone, and the quotient is off by a few ulp at most) */
static void u8_table(float lo, float k, float *tab)
{
    tab[0] = -FLT_MAX, tab[256] = FLT_MAX;
    for (int l = 1; l < 256; l++) {
        uint32_t a = f2o(-FLT_MAX), b = f2o(FLT_MAX);   /* level(a) < l <= level(b) */
        if (u8_level(o2f(a), lo, k) >= l) {
            tab[l] = -FLT_MAX;
            continue;
        }
        while (b - a > 1) {
            const uint32_t m = a + (b - a) / 2;
            if (u8_level(o2f(m), lo, k) >= l) b = m;
            else a = m;
        }
        tab[l] = o2f(b);
    }
}
/* the device side: y's level (an approximate divide, then one step either way by the thresholds), y == 0 the input's byte */
static nt u8_graph(nt y, nt x8, float lo, float k, const float *tab)
{
    nt T = nt_input(NT_F32, 1, (int64_t[]){257}, tab);
    nt q = nt_clamp(nt_adds(nt_div(nt_adds(y, -(double)lo), nt_const(k)), 0.5), 0, 255);
    nt d0 = nt_cast(q, NT_I32), f0 = nt_cast(d0, NT_F32);
    nt up = nt_ge(y, nt_gather(T, nt_cast(nt_adds(f0, 1), NT_I32))), dn = nt_lt(y, nt_gather(T, d0));
    nt l = nt_clamp(nt_add(f0, nt_sub(nt_cast(up, NT_F32), nt_cast(dn, NT_F32))), 0, 255);
    return nt_where(nt_eq(y, nt_const(0)), x8, nt_cast(l, NT_U8));
}

/* ---- the writer: a batch's outputs scattered into the volume (on its own threads, while the device runs the next batch) ----
   Store: an exact net under constant blending gives every output the same value from any tile that keeps it, so a tile's kept
   outputs are written in place (no weights; voxels no tile keeps hold the empty value). Otherwise weighted sums (accjob). */
typedef struct {
    const void *y;
    void *out;
    int64_t Tq[3], vlo[3], vhi[3], go[3], os[3];
    int cout, es;   /* (es: the element's bytes, 4 or 1: dst_u8) */
} storejob;
static void store_slice(void *ctx, int64_t z0, int64_t z1)
{
    const storejob *j = ctx;
    const int64_t TV = j->Tq[0] * j->Tq[1] * j->Tq[2], OV = j->os[0] * j->os[1] * j->os[2];
    int64_t xe = j->vhi[2];
    if (j->go[2] + xe > j->os[2] - 1) xe = j->os[2] - 1 - j->go[2];
    if (xe < j->vlo[2]) return;
    for (int64_t z = j->vlo[0] + z0; z < j->vlo[0] + z1; z++) {
        if (j->go[0] + z >= j->os[0]) continue;
        for (int64_t y = j->vlo[1]; y <= j->vhi[1] && j->go[1] + y < j->os[1]; y++) {
            const int64_t g = ((j->go[0] + z) * j->os[1] + j->go[1] + y) * j->os[2] + j->go[2], t = (z * j->Tq[1] + y) * j->Tq[2];
            for (int c = 0; c < j->cout; c++)
                memcpy((char *)j->out + (c * OV + g + j->vlo[2]) * j->es, (const char *)j->y + (c * TV + t + j->vlo[2]) * j->es, (size_t)((xe - j->vlo[2] + 1) * j->es));
        }
    }
}
typedef struct {
    void (*fn)(void *, int64_t, int64_t);
    void *ctx;
    int64_t n;
    _Atomic int64_t next;
} wpar_t;
static void *wpar_run(void *arg)
{
    wpar_t *w = arg;
    for (int64_t i; (i = atomic_fetch_add(&w->next, 4)) < w->n;) w->fn(w->ctx, i, i + 4 < w->n ? i + 4 : w->n);
    return nullptr;
}
static void wpar(int64_t n, void (*fn)(void *, int64_t, int64_t), void *ctx)   /* (nwc_pfor's pool belongs to the main thread) */
{
    wpar_t w = {.fn = fn, .ctx = ctx, .n = n};
    pthread_t th[8];
    int nth = 0;
    for (int i = 0; i < 8 && (int64_t)i * 16 < n; i++)
        if (!pthread_create(&th[nth], nullptr, wpar_run, &w)) nth++;
    wpar_run(&w);
    for (int i = 0; i < nth; i++) pthread_join(th[i], nullptr);
}

typedef struct {
    nt_vol_opts *o;
    const field *fd;
    int store;
    int64_t T[3], V[3], Tq[3], Vq[3], jlo[3], jhi[3];
    const float *w[3];
    float *acc, *wsum, *out;
    uint8_t *out8;   /* (dst_u8: the store's bytes; ybuf then holds bytes) */
    /* the jobs: ybuf[b] holds n tiles' outputs, origins org[b] */
    float *ybuf[2];
    int64_t (*org[2])[3];
    int n[2], busy[2], stop;
    int64_t next;   /* the job the writer takes next (jobs alternate between the buffers) */
    double write_s;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} writer;
static void scatter(writer *W, const int64_t cr[3], const void *yv, int par)
{
    const nt_vol_opts *o = W->o;
    int64_t vlo[3], vhi[3], go[3];
    for (int a = 0; a < 3; a++) {
        const axres *r = &W->fd->ax[a];
        go[a] = cr[a] * r->num / r->den;
        vlo[a] = cr[a] == 0 ? 0 : W->jlo[a];
        vhi[a] = cr[a] + W->T[a] >= W->V[a] ? W->Tq[a] - 1 : W->jhi[a];
    }
    if (W->store) {
        storejob J = {.y = yv, .out = W->out8 ? (void *)W->out8 : (void *)W->out, .cout = o->cout, .es = W->out8 ? 1 : (int)sizeof(float)};
        memcpy(J.Tq, W->Tq, sizeof J.Tq), memcpy(J.vlo, vlo, sizeof vlo), memcpy(J.vhi, vhi, sizeof vhi), memcpy(J.go, go, sizeof go);
        memcpy(J.os, o->out_shape, sizeof J.os);
        if (par) nwc_pfor(vhi[0] - vlo[0] + 1, 1, store_slice, &J);
        else wpar(vhi[0] - vlo[0] + 1, store_slice, &J);
    } else {
        accjob J = {.y = (const float *)yv, .acc = W->acc, .wsum = W->wsum, .cout = o->cout};
        for (int a = 0; a < 3; a++) J.w[a] = W->w[a], J.Tq[a] = W->Tq[a], J.Vq[a] = W->Vq[a], J.go[a] = go[a], J.vlo[a] = vlo[a], J.vhi[a] = vhi[a];
        if (par) nwc_pfor(vhi[0] - vlo[0] + 1, 1, acc_slice, &J);
        else wpar(vhi[0] - vlo[0] + 1, acc_slice, &J);
    }
}
static void *writer_main(void *arg)
{
    writer *W = arg;
    const int64_t TQ = W->Tq[0] * W->Tq[1] * W->Tq[2] * W->o->cout;
    pthread_mutex_lock(&W->mu);
    for (;;) {
        const int b = (int)(W->next & 1);
        while (!W->busy[b] && !W->stop) pthread_cond_wait(&W->cv, &W->mu);
        if (!W->busy[b]) break;
        pthread_mutex_unlock(&W->mu);
        const double t0 = now();
        for (int i = 0; i < W->n[b]; i++) scatter(W, W->org[b][i], (const char *)W->ybuf[b] + i * TQ * (W->out8 ? 1 : (int64_t)sizeof(float)), 0);
        W->write_s += now() - t0;
        pthread_mutex_lock(&W->mu);
        W->busy[b] = 0, W->next++;
        pthread_cond_broadcast(&W->cv);
    }
    pthread_mutex_unlock(&W->mu);
    return nullptr;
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

/* The empty value in store mode. y0, the net on a tile of zeros, is what part 1 gives a skipped tile's kept outputs: inside the
   valid core it does not depend on the position (a tile of zeros), within the halo of the volume's border it does (padding). An
   output q along an axis takes y0 at tile position q below the core (a tile at origin 0), Tq - (Vq - q) above it (the last
   tile), else the core's first; it is used when y0 is invariant to the core positions (checked), so the result is part 1's. */
typedef struct {
    float *out;
    const float *y0;
    const int64_t *map[3];   /* output coordinate -> tile position, per axis */
    int64_t os[3], Tq[3];
    int cout;
    uint8_t *out8;           /* (dst_u8: the bytes, y0's level or the input's byte where y0 is 0) */
    const uint8_t *in8;
    float lo, k;
} fillj;
static void fill_slice(void *ctx, int64_t z0, int64_t z1)
{
    const fillj *j = ctx;
    const int64_t OV = j->os[0] * j->os[1] * j->os[2], TQ = j->Tq[0] * j->Tq[1] * j->Tq[2];
    if (j->out8) {
        for (int64_t z = z0; z < z1; z++)
            for (int64_t y = 0; y < j->os[1]; y++) {
                const int64_t g = (z * j->os[1] + y) * j->os[2];
                const float *t = j->y0 + (j->map[0][z] * j->Tq[1] + j->map[1][y]) * j->Tq[2];
                for (int64_t x = 0; x < j->os[2]; x++) {
                    const float v = t[j->map[2][x]];
                    j->out8[g + x] = v == 0.0f ? j->in8[g + x] : u8_level(v, j->lo, j->k);
                }
            }
        return;
    }
    for (int c = 0; c < j->cout; c++)
        for (int64_t z = z0; z < z1; z++)
            for (int64_t y = 0; y < j->os[1]; y++) {
                float *o = j->out + c * OV + (z * j->os[1] + y) * j->os[2];
                const float *t = j->y0 + c * TQ + (j->map[0][z] * j->Tq[1] + j->map[1][y]) * j->Tq[2];
                for (int64_t x = 0; x < j->os[2]; x++) o[x] = t[j->map[2][x]];
            }
}
static int64_t tile_pos(int64_t q, int64_t jlo, int64_t jhi, int64_t Tq, int64_t Vq)
{
    return q < jlo ? q : q > Vq - Tq + jhi ? Tq - (Vq - q) : jlo;
}

int nt_infer_volume(nt_net_fn net, void *ctx, nt_vol_opts *o)
{
    const double t0 = now();
    if (o->cin < 1) o->cin = 1;
    int64_t full[3];
    o->tiles_skipped = o->tiles_run = 0, o->block_frac = 0, o->read_s = o->wait_s = o->write_s = 0, o->stored = 0;
    if (o->arr) {
        nt_arr_shape(o->arr[0], full);
        for (int c = 1; c < o->cin; c++) {
            int64_t s[3];
            nt_arr_shape(o->arr[c], s);
            if (memcmp(s, full, sizeof s)) return fprintf(stderr, "nwc: nt_infer_volume: input arrays of different shapes\n"), -1;
        }
        for (int a = 0; a < 3; a++) o->shape[a] = o->box[3] ? o->box[3 + a] : full[a];
        if (!o->box[3]) memset(o->box, 0, sizeof o->box);
    } else if (!o->src && !o->src_u8 && !o->plan_only) return fprintf(stderr, "nwc: nt_infer_volume: no input\n"), -1;
    if (o->src_u8 && (o->src || o->arr || o->block > 0)) return fprintf(stderr, "nwc: nt_infer_volume: src_u8 is the only input, without block\n"), -1;
    if (!o->arr) memcpy(full, o->shape, sizeof full);
    const int64_t B = o->plan_only || o->block > 0 || o->batch < 1 ? 1 : o->batch;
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
        o->peak_bytes = tile_bytes(net, ctx, o->cin, T, B);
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
                b = tile_bytes(net, ctx, o->cin, Tt, B);
                if (ntried < 64) memcpy(tried[ntried], Tt, sizeof Tt), tb[ntried++] = b;
            }
            if (o->verbose > 1) fprintf(stderr, "nwc tile: %lldx%lldx%lld x%lld: %.1f MB\n", (long long)Tt[0], (long long)Tt[1], (long long)Tt[2], (long long)B, b / 1e6);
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
    /* the dense grid's origins */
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
        fprintf(stderr, "nwc tile: field halo %lld/%lld %lld/%lld %lld/%lld, period %lld %lld %lld%s; tile %lldx%lldx%lld%s (%.1f MB of %.1f), %lld tiles\n",
                (long long)o->halo_lo[0], (long long)o->halo_hi[0], (long long)o->halo_lo[1], (long long)o->halo_hi[1], (long long)o->halo_lo[2],
                (long long)o->halo_hi[2], (long long)o->align[0], (long long)o->align[1], (long long)o->align[2], o->exact ? "" : " (statistics: approximate)",
                (long long)T[0], (long long)T[1], (long long)T[2], B > 1 ? " batched" : "", o->peak_bytes / 1e6, vram / 1e6, (long long)o->ntiles);
    /* weights per axis over a tile's outputs */
    float *w[3];
    for (int a = 0; a < 3; a++) {
        w[a] = malloc((size_t)Tq[a] * sizeof *w[a]);
        const double sg = (o->sigma > 0 ? o->sigma : 0.125) * (double)Tq[a], cc = (Tq[a] - 1) / 2.0;
        for (int64_t j = 0; j < Tq[a]; j++)
            w[a][j] = o->blend == NT_BLEND_GAUSS ? (float)fmax(exp(-(j - cc) * (j - cc) / (2 * sg * sg)), 1e-4) : 1.0f;
    }
    const int64_t TV = T[0] * T[1] * T[2], TQ = Tq[0] * Tq[1] * Tq[2], OV = o->out_shape[0] * o->out_shape[1] * o->out_shape[2];
    const int sparse = !o->plan_only && (o->mask_zarr || o->mask || o->skip_below || o->block > 0);
    /* what a skipped tile (or an inactive block) outputs: 0, or the net on a tile of zeros (the batch's program) */
    float *y0 = nullptr;
    int y0const = 1;
    int64_t *pmap[3] = {nullptr, nullptr, nullptr};
    if (sparse) {
        y0 = calloc((size_t)(TQ * o->cout * B), sizeof *y0);
        if (o->empty == NT_EMPTY_NET) {
            float *z = calloc((size_t)(TV * o->cin * B), sizeof *z);
            nt_step_begin();
            nt_out(net(ctx, nt_input(NT_F32, 5, (int64_t[]){B, o->cin, T[0], T[1], T[2]}, z)), y0);
            nt_step_end();
            free(z);
            for (int c = 0; c < o->cout && y0const; c++)   /* invariant to the core positions? */
                for (int64_t z = 0; z < Tq[0] && y0const; z++)
                    for (int64_t y = 0; y < Tq[1] && y0const; y++)
                        for (int64_t x = 0; x < Tq[2] && y0const; x++) {
                            const int64_t cz = z >= jlo[0] && z <= jhi[0] ? jlo[0] : z, cy = y >= jlo[1] && y <= jhi[1] ? jlo[1] : y,
                                          cx = x >= jlo[2] && x <= jhi[2] ? jlo[2] : x;
                            y0const = !memcmp(&y0[c * TQ + (z * Tq[1] + y) * Tq[2] + x], &y0[c * TQ + (cz * Tq[1] + cy) * Tq[2] + cx], sizeof(float));
                        }
        }
        for (int a = 0; a < 3; a++) {
            pmap[a] = malloc((size_t)(o->out_shape[a] + 1) * sizeof *pmap[a]);
            for (int64_t q = 0; q < o->out_shape[a]; q++) pmap[a][q] = tile_pos(q, jlo[a], jhi[a], Tq[a], Vq[a]);
        }
    }
    /* store mode (writer): exact net, constant blending, an empty value invariant inside the core */
    const int store = o->exact && o->blend == NT_BLEND_CONST && y0const && o->block <= 0 && !o->plan_only;
    o->stored = store;
    const int u8o = o->dst_u8 && !o->plan_only;
    if (u8o) {
        int ok = store && o->src_u8 && o->cin == 1 && o->cout == 1 && !o->dst && !o->dst_zarr && o->u8_k > 0;
        for (int a = 0; a < 3; a++) ok &= o->out_shape[a] == o->shape[a] && Tq[a] == T[a];
        if (!ok)
            return fprintf(stderr, "nwc: nt_infer_volume: dst_u8 needs src_u8, one channel in and out at the input's scale, store mode (an exact net, "
                                   "constant blending), u8_k > 0, and no dst / dst_zarr\n"), -1;
    }
    float u8tab[257];
    if (u8o) u8_table(o->u8_lo, o->u8_k, u8tab);
    float *acc = nullptr, *wsum = nullptr, *out = nullptr;
    if (store) {
        out = u8o ? (float *)(void *)o->dst_u8 : o->dst ? o->dst : malloc((size_t)(OV * o->cout) * sizeof *out);
        if (out && sparse) {
            fillj F = {.out = out, .y0 = y0, .map = {pmap[0], pmap[1], pmap[2]}, .cout = o->cout};
            if (u8o) F.out8 = o->dst_u8, F.in8 = o->src_u8, F.lo = o->u8_lo, F.k = o->u8_k;
            memcpy(F.os, o->out_shape, sizeof F.os), memcpy(F.Tq, Tq, sizeof F.Tq);
            nwc_pfor(o->out_shape[0], 1, fill_slice, &F);
        }
    } else {
        const int64_t VV = Vq[0] * Vq[1] * Vq[2];
        acc = calloc((size_t)(VV * o->cout), sizeof *acc), wsum = calloc((size_t)VV, sizeof *wsum);
    }
    /* (page-locked: an async step's output downloads straight into it, while the next tile runs) */
    float *ybuf[2] = {nt_host_alloc((size_t)(TQ * o->cout * B) * sizeof(float)), nt_host_alloc((size_t)(TQ * o->cout * B) * sizeof(float))};
    if ((!out && !acc) || (acc && !wsum) || !ybuf[0] || !ybuf[1]) {
        fprintf(stderr, "nwc: nt_infer_volume: out of host memory\n");
        return -1;
    }
    /* the tiles to run: the dense grid, less the tiles the mask calls empty (compacted, in order) */
    reader R = {.o = o, .B = B};
    memcpy(R.T, T, sizeof T);
    int64_t (*skip)[3] = nullptr, nskip = 0;
    occ m = {0};
    const int masked = !o->plan_only && (o->mask_zarr || o->mask);
    if (masked && occ_load(o, full, &m)) return -1;
    {
        R.ntile = o->ntiles;
        R.crop = malloc((size_t)o->ntiles * sizeof *R.crop);
        for (int64_t k = 0, i = 0; i < no[0]; i++)
            for (int64_t j = 0; j < no[1]; j++)
                for (int64_t l = 0; l < no[2]; l++, k++) R.crop[k][0] = org[0][i], R.crop[k][1] = org[1][j], R.crop[k][2] = org[2][l];
        if (masked) {
            uint8_t *run = malloc((size_t)o->ntiles);
            mask_tiles(o, &m, T, R.crop, o->ntiles, run);
            skip = malloc((size_t)o->ntiles * sizeof *skip);
            int64_t na = 0;
            for (int64_t k = 0; k < o->ntiles; k++)
                if (run[k]) memmove(R.crop[na++], R.crop[k], sizeof *R.crop);
                else memcpy(skip[nskip++], R.crop[k], sizeof *skip);
            free(run);
            R.ntile = na;
            if (o->verbose) fprintf(stderr, "nwc tile: the mask skips %lld of %lld tiles\n", (long long)nskip, (long long)o->ntiles);
        }
    }
    free(m.S);
    if (o->plan_only && R.ntile > 1) R.ntile = 1;
    int64_t nb[3] = {0}, NB = 0, nact = 0, nblk = 0;
    float *bm = nullptr;
    uint8_t *braw = nullptr;
    if (!o->plan_only && o->block > 0) {
        for (int a = 0; a < 3; a++) nb[a] = (T[a] + o->block - 1) / o->block;
        NB = nb[0] * nb[1] * nb[2], bm = malloc((size_t)NB * sizeof *bm), braw = malloc((size_t)NB);
    }
    R.empty = calloc((size_t)R.ntile + 1, 1);
    for (int s = 0; s < NSLOT; s++) R.buf[s] = malloc((size_t)(TV * o->cin * B) * (o->src_u8 ? 1 : sizeof(float))), R.tl[s] = malloc((size_t)B * sizeof *R.tl[s]);
    pthread_mutex_init(&R.mu, nullptr), pthread_cond_init(&R.cv, nullptr);
    writer W = {.o = o, .fd = &fd, .store = store, .acc = acc, .wsum = wsum, .out = out, .out8 = u8o ? o->dst_u8 : nullptr, .ybuf = {ybuf[0], ybuf[1]}};
    memcpy(W.T, T, sizeof T), memcpy(W.V, V, sizeof V), memcpy(W.Tq, Tq, sizeof Tq), memcpy(W.Vq, Vq, sizeof Vq), memcpy(W.jlo, jlo, sizeof jlo),
        memcpy(W.jhi, jhi, sizeof jhi);
    for (int a = 0; a < 3; a++) W.w[a] = w[a];
    W.org[0] = malloc((size_t)B * sizeof *W.org[0]), W.org[1] = malloc((size_t)B * sizeof *W.org[1]);
    pthread_mutex_init(&W.mu, nullptr), pthread_cond_init(&W.cv, nullptr);
    pthread_t th, wth;
    pthread_create(&th, nullptr, reader_main, &R);
    pthread_create(&wth, nullptr, writer_main, &W);
    o->analyse_s = now() - t0;
    double tf = now(), t1 = tf;
    int64_t job = 0;
    /* the tiles after the first run as async steps (nt_step_end_async): a tile's output lands while the next one computes (the
       download on the copy stream), so it goes to the writer once the next tile is launched (or at the end, nt_sync).
       NWC_VOL_SYNC=1: each waited for. volinfer 512^3, RTX PRO 4500: 2.43e7 -> 2.48e7 voxels/s */
    const int vasync = !(getenv("NWC_VOL_SYNC") && strcmp(getenv("NWC_VOL_SYNC"), "0"));
    struct { int on, b, n, fill; } pj = {0};
    float *pbm[2] = {nullptr, nullptr};   /* (a pending tile's block map: the next tile's tile_blocks writes bm) */
    /* a tile's output delivered: its inactive blocks' outputs (at the output's resolution, through the scale) as a skipped tile's,
       then to the writer */
    #define TILE_DONE(bb, nn, mask)                                                                                                         \
        do {                                                                                                                              \
            const float *mk_ = (mask);                                                                                                    \
            if (mk_)                                                                                                                      \
                for (int64_t z = 0; z < Tq[0]; z++)                                                                                       \
                    for (int64_t yy = 0; yy < Tq[1]; yy++)                                                                                \
                        for (int64_t xx = 0; xx < Tq[2]; xx++) {                                                                          \
                            const int64_t iz = z * fd.ax[0].den / fd.ax[0].num / o->block, iy = yy * fd.ax[1].den / fd.ax[1].num / o->block, \
                                          ix = xx * fd.ax[2].den / fd.ax[2].num / o->block;                                               \
                            if (mk_[(iz * nb[1] + iy) * nb[2] + ix] != 0.f) continue;                                                     \
                            const int64_t q = (z * Tq[1] + yy) * Tq[2] + xx;                                                              \
                            for (int c = 0; c < o->cout; c++) ybuf[bb][c * TQ + q] = y0[c * TQ + q];                                      \
                        }                                                                                                                 \
            pthread_mutex_lock(&W.mu);                                                                                                    \
            W.n[bb] = (nn), W.busy[bb] = 1, job++;                                                                                        \
            pthread_cond_broadcast(&W.cv);                                                                                                \
            pthread_mutex_unlock(&W.mu);                                                                                                  \
        } while (0)
    int64_t nrun = 0;   /* (the tiles launched: their output buffers alternate) */
    for (int64_t bi = 0;; bi++) {
        const int s = (int)(bi % NSLOT);
        const double tw = now();
        pthread_mutex_lock(&R.mu);
        while (R.state[s] != 2 && !(R.done && R.filled == bi)) pthread_cond_wait(&R.cv, &R.mu);
        const int have = R.state[s] == 2, n = have ? R.nt[s] : 0;
        pthread_mutex_unlock(&R.mu);
        if (bi) o->wait_s += now() - tw;
        if (!have) break;
        if (!n) {   /* (only empty tiles) */
            pthread_mutex_lock(&R.mu);
            R.state[s] = 0;
            pthread_cond_broadcast(&R.cv);
            pthread_mutex_unlock(&R.mu);
            continue;
        }
        int64_t na = NB;
        if (bm) na = tile_blocks(o, R.buf[s], T, nb, bm, braw), nact += na, nblk += NB;
        const int b = (int)(nrun & 1);
        pthread_mutex_lock(&W.mu);   /* the writer is done with this output buffer */
        while (W.busy[b]) pthread_cond_wait(&W.cv, &W.mu);
        pthread_mutex_unlock(&W.mu);
        for (int i = 0; i < n; i++) memcpy(W.org[b][i], R.crop[R.tl[s][i]], sizeof *R.crop);
        nt_step_begin();
        nt x = nt_input(o->src_u8 ? NT_U8 : NT_F32, 5, (int64_t[]){B, o->cin, T[0], T[1], T[2]}, R.buf[s]);   /* (copied: the slot is free again) */
        const nt x8 = x;
        if (o->src_u8) x = nt_cast(x, NT_F32);   /* (widened on the device) */
        pthread_mutex_lock(&R.mu);
        R.state[s] = 0;
        pthread_cond_broadcast(&R.cv);
        pthread_mutex_unlock(&R.mu);
        if (bm && na < NB) nt_sparse_begin(nt_input(NT_F32, 5, (int64_t[]){1, 1, nb[0], nb[1], nb[2]}, bm), o->block, T);
        nt y = net(ctx, x);
        nt_sparse_end();
        if (u8o) nt_out_u8(u8_graph(y, x8, o->u8_lo, o->u8_k, u8tab), (uint8_t *)(void *)ybuf[b]);
        else nt_out(y, ybuf[b]);
        const int as = vasync && bi > 0 && !o->plan_only;   /* (the first: compiled and timed on its own) */
        if (as) nt_step_end_async();
        else nt_step_end();
        nrun++;
        o->tiles_run += n;
        if (pj.on) {   /* (the tile before: delivered by this launch) */
            TILE_DONE(pj.b, pj.n, pj.fill ? pbm[pj.b] : nullptr);
            pj.on = 0;
        }
        if (bi == 0) t1 = now(), o->first_s = t1 - tf;
        if (o->plan_only) break;   /* the tile program is compiled (and recorded) */
        const int fill = bm && na < NB;
        if (as) {
            if (fill) {
                if (!pbm[b]) pbm[b] = malloc((size_t)NB * sizeof *bm);
                memcpy(pbm[b], bm, (size_t)NB * sizeof *bm);
            }
            pj.on = 1, pj.b = b, pj.n = n, pj.fill = fill;
        } else TILE_DONE(b, n, fill ? bm : nullptr);
    }
    if (pj.on) {
        nt_sync();
        TILE_DONE(pj.b, pj.n, pj.fill ? pbm[pj.b] : nullptr);
        pj.on = 0;
    }
    #undef TILE_DONE
    pthread_mutex_lock(&R.mu);
    R.stop = 1;
    pthread_cond_broadcast(&R.cv);
    pthread_mutex_unlock(&R.mu);
    pthread_join(th, nullptr);
    pthread_mutex_lock(&W.mu);
    W.stop = 1;
    pthread_cond_broadcast(&W.cv);
    pthread_mutex_unlock(&W.mu);
    pthread_join(wth, nullptr);
    o->read_s = R.read_s, o->write_s = W.write_s;
    /* tiles not run: the empty value over their kept outputs (store mode holds it already) */
    int64_t nempty = 0;
    for (int64_t k = 0; k < R.ntile && !o->plan_only; k++)
        if (R.empty[k]) {
            nempty++;
            if (!store) scatter(&W, R.crop[k], y0, 1);
        }
    if (!store)
        for (int64_t k = 0; k < nskip; k++) scatter(&W, skip[k], y0, 1);
    o->tiles_skipped = o->ntiles - o->tiles_run > 0 ? o->ntiles - o->tiles_run : 0;
    if (nblk) o->block_frac = (double)nact / (double)nblk;
    free(skip), free(bm), free(braw), free(R.empty);
    for (int s = 0; s < NSLOT; s++) free(R.buf[s]), free(R.tl[s]);
    if (u8o) nt_out_u8_done((uint8_t *)(void *)ybuf[0]), nt_out_u8_done((uint8_t *)(void *)ybuf[1]);
    free(W.org[0]), free(W.org[1]), nt_host_free(ybuf[0]), nt_host_free(ybuf[1]), free(pbm[0]), free(pbm[1]);
    pthread_mutex_destroy(&R.mu), pthread_cond_destroy(&R.cv), pthread_mutex_destroy(&W.mu), pthread_cond_destroy(&W.cv);
    if (o->plan_only) {
        free(R.crop), free(acc), free(wsum), free(y0), free(pmap[0]), free(pmap[1]), free(pmap[2]);
        if (out != o->dst && out != (float *)(void *)o->dst_u8) free(out);
        for (int a = 0; a < 3; a++) free(org[a]), free(w[a]), free(fd.ax[a].lo), free(fd.ax[a].hi);
        return 0;
    }
    o->seconds = now() - t1;
    const double vox = (double)o->shape[0] * o->shape[1] * o->shape[2];
    o->voxels_per_s = o->ntiles > 1 && o->seconds > 0 ? vox * (double)(o->ntiles - 1) / (double)o->ntiles / o->seconds : vox / o->first_s;
    int rc = R.err ? -1 : 0;
    if (R.err) fprintf(stderr, "nwc: nt_infer_volume: reading the input: %s\n", nt_data_error());
    if (!store) {   /* normalise into the output */
        const int64_t VV = Vq[0] * Vq[1] * Vq[2];
        out = o->dst ? o->dst : malloc((size_t)(OV * o->cout) * sizeof *out);
        for (int c = 0; c < o->cout; c++)
            for (int64_t z = 0; z < o->out_shape[0]; z++)
                for (int64_t y = 0; y < o->out_shape[1]; y++)
                    for (int64_t x = 0; x < o->out_shape[2]; x++) {
                        const int64_t g = (z * Vq[1] + y) * Vq[2] + x;
                        out[((c * o->out_shape[0] + z) * o->out_shape[1] + y) * o->out_shape[2] + x] = wsum[g] > 0 ? acc[c * VV + g] / wsum[g] : NAN;
                    }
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
    if (out != o->dst && out != (float *)(void *)o->dst_u8) free(out);
    o->total_s = now() - t0;
    if (o->verbose)
        fprintf(stderr,
                "nwc tile: %lld tiles run of a %lld-tile grid (%lld read and found empty%s; %s): analysis + tile choice %.2f s, first batch %.2f s, the rest "
                "%.2f s (waiting for reads %.2f s; reading %.2f s, writing %.2f s, on their threads): %.3g voxels/s; in all %.2f s\n",
                (long long)o->tiles_run, (long long)o->ntiles, (long long)nempty, o->block > 0 ? ", block-sparse" : "", store ? "stored" : "blended",
                o->analyse_s, o->first_s, o->seconds, o->wait_s, o->read_s, o->write_s, o->voxels_per_s, o->total_s);
    free(R.crop), free(acc), free(wsum), free(y0), free(pmap[0]), free(pmap[1]), free(pmap[2]);
    for (int a = 0; a < 3; a++) free(org[a]), free(w[a]), free(fd.ax[a].lo), free(fd.ax[a].hi);
    return rc;
}
