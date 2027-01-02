/* `nwc fuzz`: random small graphs, each run by the reference (ref.c, f64) and by the backend (NWC_BACKEND / the GPU, in
   whatever mode the environment sets: NWC_ACT, NWC_GRAPHOPT, NWC_PREC ...), their outputs compared; a graph whose outputs
   differ, or that the backend cannot run where the reference can, is reduced (ops dropped, operands replaced, inputs
   shrunk, while it still fails the same way) and written as a program file that `nwc fuzz --replay` runs again.

   A program: inputs (f32, values from a seed) and ops, one per line, each op's value numbered after the inputs':
       in RANK D0 D1 ...                               an input (the value nin..)
       op NAME A B I0 I1 I2 I3 D                       an op on values A, B (-1: none), integer and real attributes
       grad                                            the outputs are the gradients of sum(mean(leaf^2)) w.r.t. the inputs
   The outputs are the values no op reads (the leaves), and with `grad` the inputs' gradients as well. Each op is one the
   reference and the backend must agree on to f32 rounding: the domains of log, sqrt, rsqrt, recip, div are kept positive
   (x^2 + 1/2), exp's argument clamped, comparisons only between inputs (exact in both). A run is a child process each
   (a crash or an nwc_fail is that run's result, not the fuzzer's end).

   usage: nwc fuzz [-n N] [-s SEED] [-k OPS] [-o DIR] [-t TOL] [-g] [-c] [-w SECONDS] [--no-reduce] [--replay FILE]
     -n N        programs (default 100), seeds SEED .. SEED+N-1 (default 1)
     -k OPS      ops a program (default 8)
     -g          with gradients (half the programs: -g 2 all)
     -c          programs shaped like a 3-D conv net and its loss: [N][C][D][H][W] with 8 or 16 channels and sides of 8 to 16,
                 the inputs of different sides, mostly 3^3 convs, norms, activations and sums and means over the channels. Small
                 random graphs never reach what lower.c hangs onto a direct conv's epilogue (its sizes, NWC_GEMM=bf16)
     -w SECONDS  what a run may take, compiling included (default 600); over it: the backend fails (142)
     -o DIR      failures written there as DIR/fz-SEED.txt and DIR/fz-SEED.min.txt (default .)
     -t TOL      the relative error allowed (|got - ref| / (1 + the largest |ref| of that output tensor); default max(2e-4, 4 x the GEMM's epsilon); a
                 program with a conv under NWC_ACT=fp8 / mx4: 2^-3 / 2^-1, as grad_test's jit_vs_ref)
   Exit status: 0 no failure, 1 failures (each: its seed, the reduced program, the first differing output). */
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include "nwc.h"
#include "jit.h"

enum { FZ_MAXIN = 8, FZ_MAXOP = 64, FZ_MAXR = 5, FZ_OUTCAP = 1 << 20 };

/* the ops (names as the program files have them) */
#define FZ_OPS(X)                                                                                                      \
    X(neg) X(exp) X(log) X(sqrt) X(rsqrt) X(recip) X(relu) X(sigmoid) X(tanh) X(gelu) X(adds) X(muls) X(clamp)         \
    X(add) X(sub) X(mul) X(div) X(max) X(min) X(where) X(sum) X(amax) X(mean) X(softmax) X(logsoftmax) X(lse)          \
    X(transpose) X(flip) X(slice) X(pad) X(concat) X(merge) X(split) X(expand) X(matmul) X(conv) X(lnorm) X(gnorm)
#define FZ_ENUM(n) FZ_##n,
#define FZ_NAME(n) #n,
enum { FZ_OPS(FZ_ENUM) FZ_NOPS };
static const char *const fz_names[] = {FZ_OPS(FZ_NAME)};

typedef struct {
    int op, a, b, i[4];
    double d;
} fz_op;
typedef struct {
    int nin, nop, grad;
    int inr[FZ_MAXIN];
    int64_t ind[FZ_MAXIN][FZ_MAXR];
    fz_op ops[FZ_MAXOP];
} fz_prog;

/* ---- shapes (the generator's own inference, mirroring the ops) ---- */
typedef struct {
    int r;
    int64_t d[FZ_MAXR];
} fz_shape;

static uint64_t rs;
static uint64_t rnd(void) { return rs = nwc_hash(rs, 0x5eed); }
static int rn(int n) { return n > 0 ? (int)(rnd() % (uint64_t)n) : 0; }
static double rf(void) { return (double)(rnd() >> 11) * 0x1p-53; }

static int64_t numel(const fz_shape *s)
{
    int64_t n = 1;
    for (int k = 0; k < s->r; k++) n *= s->d[k];
    return n;
}
static int same(const fz_shape *a, const fz_shape *b)
{
    if (a->r != b->r) return 0;
    for (int k = 0; k < a->r; k++)
        if (a->d[k] != b->d[k]) return 0;
    return 1;
}
/* b broadcasts to a (the same rank, each of b's dims a's or 1) */
static int bcast(const fz_shape *a, const fz_shape *b)
{
    if (a->r != b->r) return 0;
    for (int k = 0; k < a->r; k++)
        if (b->d[k] != a->d[k] && b->d[k] != 1) return 0;
    return 1;
}

/* the shape of op o's value, or -1 when it cannot be made from these operands */
static int infer(const fz_op *o, const fz_shape *A, const fz_shape *B, fz_shape *y)
{
    *y = *A;
    switch (o->op) {
    case FZ_add: case FZ_sub: case FZ_mul: case FZ_div: case FZ_max: case FZ_min:
        return bcast(A, B) ? 0 : -1;
    case FZ_where:
        return same(A, B) ? 0 : -1;
    case FZ_sum: case FZ_amax: case FZ_mean: {
        const unsigned ax = (unsigned)o->i[0] & ((1u << A->r) - 1);
        if (!ax) return -1;
        int r = 0;
        for (int k = 0; k < A->r; k++)
            if (!(ax >> k & 1)) y->d[r++] = A->d[k];
            else if (o->i[1]) y->d[r++] = 1;
        y->r = r;
        return r ? 0 : -1;   /* (a scalar: kept out, for simplicity of the rest) */
    }
    case FZ_softmax: case FZ_logsoftmax:
        return o->i[0] < A->r ? 0 : -1;
    case FZ_lse:
        if (o->i[0] >= A->r) return -1;
        if (o->i[1]) y->d[o->i[0]] = 1;
        else {
            if (A->r < 2) return -1;
            for (int k = o->i[0]; k < A->r - 1; k++) y->d[k] = A->d[k + 1];
            y->r--;
        }
        return 0;
    case FZ_transpose:
        if (o->i[0] >= A->r || o->i[1] >= A->r) return -1;
        y->d[o->i[0]] = A->d[o->i[1]], y->d[o->i[1]] = A->d[o->i[0]];
        return 0;
    case FZ_slice: {   /* axis i0: [i1, i2) */
        const int ax = o->i[0];
        if (ax >= A->r || o->i[1] < 0 || o->i[2] <= o->i[1] || o->i[2] > A->d[ax]) return -1;
        y->d[ax] = o->i[2] - o->i[1];
        return 0;
    }
    case FZ_pad:
        if (o->i[0] >= A->r) return -1;
        y->d[o->i[0]] += o->i[1] + o->i[2];
        return 0;
    case FZ_concat:
        if (o->i[0] >= A->r || A->r != B->r) return -1;
        for (int k = 0; k < A->r; k++)
            if (k != o->i[0] && A->d[k] != B->d[k]) return -1;
        y->d[o->i[0]] = A->d[o->i[0]] + B->d[o->i[0]];
        return 0;
    case FZ_merge:   /* axes i0, i0 + 1 one */
        if (o->i[0] + 1 >= A->r) return -1;
        y->d[o->i[0]] = A->d[o->i[0]] * A->d[o->i[0] + 1];
        for (int k = o->i[0] + 1; k < A->r - 1; k++) y->d[k] = A->d[k + 1];
        y->r--;
        return 0;
    case FZ_split:   /* axis i0 as [i1, d / i1] */
        if (o->i[0] >= A->r || A->r >= FZ_MAXR || o->i[1] < 1 || A->d[o->i[0]] % o->i[1]) return -1;
        for (int k = A->r; k > o->i[0] + 1; k--) y->d[k] = A->d[k - 1];
        y->d[o->i[0]] = o->i[1], y->d[o->i[0] + 1] = A->d[o->i[0]] / o->i[1];
        y->r++;
        return 0;
    case FZ_expand:   /* axis i0 (of size 1) to i1 */
        if (o->i[0] >= A->r || A->d[o->i[0]] != 1 || o->i[1] < 1) return -1;
        y->d[o->i[0]] = o->i[1];
        return 0;
    case FZ_matmul:   /* [.., M, K] x a new input [K, i0] */
        if (A->r < 2 || o->i[0] < 1) return -1;
        y->d[A->r - 1] = o->i[0];
        return 0;
    case FZ_conv: {   /* [N][C][spatial] with a new weight [i0][C][k..]: kernel i1 (1 or 3, padded to keep the size), stride i2 */
        if (A->r < 3 || o->i[0] < 1 || (o->i[1] != 1 && o->i[1] != 3) || o->i[2] < 1 || o->i[2] > 2) return -1;
        y->d[1] = o->i[0];
        for (int k = 2; k < A->r; k++) y->d[k] = (A->d[k] + 2 * (o->i[1] / 2) - o->i[1]) / o->i[2] + 1;
        return 0;
    }
    case FZ_gnorm:   /* [N][C][..], i0 groups */
        return A->r >= 3 && o->i[0] >= 1 && A->d[1] % o->i[0] == 0 ? 0 : -1;
    default:
        return 0;   /* elementwise, flip, lnorm */
    }
}

/* every value's shape; -1 when the program is not well made */
static int shapes(const fz_prog *p, fz_shape *s)
{
    for (int k = 0; k < p->nin; k++) {
        s[k].r = p->inr[k];
        for (int j = 0; j < p->inr[k]; j++) {
            if (p->ind[k][j] < 1) return -1;
            s[k].d[j] = p->ind[k][j];
        }
    }
    for (int k = 0; k < p->nop; k++) {
        const fz_op *o = &p->ops[k];
        const int v = p->nin + k;
        if (o->a < 0 || o->a >= v || o->b >= v) return -1;
        if (infer(o, &s[o->a], o->b >= 0 ? &s[o->b] : &s[o->a], &s[v]) < 0 || numel(&s[v]) > 1 << 16) return -1;
    }
    return 0;
}

/* ---- the generator ---- */
static int one_of(int n, const int *v) { return v[rn(n)]; }
#define ONE_OF(...) one_of((int)(sizeof (int[]){__VA_ARGS__} / sizeof(int)), (int[]){__VA_ARGS__})
static void gen(fz_prog *p, uint64_t seed, int nops, int grad, int cnet)
{
    rs = seed * 0x9e3779b97f4a7c15ull + 1;
    memset(p, 0, sizeof *p);
    p->grad = grad == 2 || (grad == 1 && rn(2));
    /* one shape for the inputs (several of them, some with dims of 1, to broadcast), rank 2..5 */
    const int r = cnet ? 5 : 2 + rn(4);
    int64_t base[FZ_MAXR];
    for (int k = 0; k < r; k++) base[k] = 1 + rn(k < 2 ? 6 : 9);
    if (cnet) base[0] = 1 + (rn(4) == 0), base[1] = ONE_OF(8, 8, 16), base[2] = base[3] = base[4] = ONE_OF(8, 12, 16);
    p->nin = 2 + rn(3);
    for (int i = 0; i < p->nin; i++) {
        p->inr[i] = r;
        for (int k = 0; k < r; k++) p->ind[i][k] = i && !cnet && rn(3) == 0 ? 1 : base[k];
        if (cnet && i && rn(3) == 0) p->ind[i][1] = 1;   /* (a mask) */
        if (cnet && i && rn(4)) p->ind[i][2] = p->ind[i][3] = p->ind[i][4] = ONE_OF(4, 6, 8);   /* (another level) */
    }
    fz_shape s[FZ_MAXIN + FZ_MAXOP];
    shapes(p, s);
    for (int tries = 0; p->nop < nops && tries < nops * 50; tries++) {
        const int nv = p->nin + p->nop;
        fz_op o = {.op = rn(FZ_NOPS), .a = nv - 1 - rn(rn(2) ? 2 : nv), .b = -1};
        const int own = cnet && rn(8);   /* (one op of eight is any) */
        if (own)
            o.op = ONE_OF(FZ_conv, FZ_conv, FZ_conv, FZ_gnorm, FZ_lnorm, FZ_relu, FZ_gelu, FZ_sigmoid, FZ_tanh, FZ_sum, FZ_sum, FZ_sum, FZ_mean, FZ_mean,
                          FZ_add, FZ_sub, FZ_mul, FZ_mul, FZ_muls, FZ_concat);
        if (own && (o.op == FZ_sum || o.op == FZ_mean) && rn(3) == 0) o.a = rn(p->nin);   /* (a loss's mask: of an input alone) */
        const fz_shape *A = &s[o.a];
        switch (o.op) {
        case FZ_adds: case FZ_muls: o.d = (rn(2) ? -1 : 1) * (0.25 + rf() * 2); break;
        case FZ_clamp: o.d = rf(); break;
        case FZ_add: case FZ_sub: case FZ_mul: case FZ_div: case FZ_max: case FZ_min: case FZ_where: {
            int c[FZ_MAXIN + FZ_MAXOP], n = 0;
            for (int v = 0; v < nv; v++)
                if (o.op == FZ_where ? v < p->nin && o.a < p->nin && same(A, &s[v]) : bcast(A, &s[v])) c[n++] = v;
            if (!n) continue;
            o.b = c[rn(n)];
            break;
        }
        case FZ_sum: case FZ_amax: case FZ_mean: o.i[0] = 1 + rn((1 << A->r) - 1), o.i[1] = rn(2); break;
        case FZ_softmax: case FZ_logsoftmax: o.i[0] = rn(A->r); break;
        case FZ_lse: o.i[0] = rn(A->r), o.i[1] = rn(2); break;
        case FZ_transpose: o.i[0] = rn(A->r), o.i[1] = rn(A->r); break;
        case FZ_flip: o.i[0] = 1 + rn((1 << A->r) - 1); break;
        case FZ_slice: {
            const int ax = rn(A->r);
            o.i[0] = ax, o.i[1] = rn((int)A->d[ax]), o.i[2] = o.i[1] + 1 + rn((int)A->d[ax] - o.i[1]);
            break;
        }
        case FZ_pad: o.i[0] = rn(A->r), o.i[1] = rn(3), o.i[2] = rn(3); break;
        case FZ_concat: {
            int c[FZ_MAXIN + FZ_MAXOP], n = 0;
            o.i[0] = rn(A->r);
            for (int v = 0; v < nv; v++) {
                fz_op t = o;
                fz_shape y;
                t.b = v;
                if (infer(&t, A, &s[v], &y) == 0) c[n++] = v;
            }
            if (!n) continue;
            o.b = c[rn(n)];
            break;
        }
        case FZ_merge: o.i[0] = rn(A->r - 1 > 0 ? A->r - 1 : 1); break;
        case FZ_split: {
            o.i[0] = rn(A->r);
            const int64_t d = A->d[o.i[0]];
            int f[16], n = 0;
            for (int q = 2; q <= d && n < 16; q++)
                if (d % q == 0) f[n++] = q;
            if (!n) continue;
            o.i[1] = f[rn(n)];
            break;
        }
        case FZ_expand: {
            int c[FZ_MAXR], n = 0;
            for (int k = 0; k < A->r; k++)
                if (A->d[k] == 1) c[n++] = k;
            if (!n) continue;
            o.i[0] = c[rn(n)], o.i[1] = 2 + rn(5);
            break;
        }
        case FZ_matmul: o.i[0] = 1 + rn(12); break;
        case FZ_conv: o.i[0] = 1 + rn(8), o.i[1] = rn(2) ? 3 : 1, o.i[2] = 1 + (rn(4) == 0); break;
        case FZ_gnorm: o.i[0] = A->r >= 3 && A->d[1] % 2 == 0 && rn(2) ? 2 : 1; break;
        default: break;
        }
        if (own && A->r == 5 && (o.op == FZ_sum || o.op == FZ_mean) && rn(4)) o.i[0] = 2, o.i[1] = 1;
        if (own && o.op == FZ_conv) {
            if (A->r != 5 || A->d[2] < 4) continue;
            o.i[0] = ONE_OF(8, 8, 16), o.i[1] = rn(5) ? 3 : 1, o.i[2] = 1 + (rn(6) == 0);
        }
        /* (a sum over hundreds of values, and a tanh of it, would tell the formats' rounding, not a fault: their mean) */
        if (cnet && o.op == FZ_sum && o.i[0] != 2) o.op = FZ_mean;
        /* (a norm over one element is 0 / sqrt(eps): what is left of a large value computed twice, not a wrong answer) */
        if (cnet && ((o.op == FZ_gnorm && (A->r < 3 || numel(A) / A->d[0] / A->d[1] < 8)) || (o.op == FZ_lnorm && A->d[A->r - 1] < 2))) continue;
        if (own && o.op == FZ_gnorm && A->r == 5 && A->d[1] % 8 == 0) o.i[0] = ONE_OF(1, 2, 8);
        fz_shape y;
        if (infer(&o, A, o.b >= 0 ? &s[o.b] : A, &y) < 0 || numel(&y) > (cnet ? 1 << 16 : 1 << 14)) continue;
        p->ops[p->nop] = o;
        s[nv] = y;
        p->nop++;
    }
    /* (and as a loss has it: the last conv's answer and what the masks hold, summed over the channels, each read by something: a sum
       that is an output is a kernel by itself) */
    int c = -1;
    for (int k = 0; cnet && k < p->nop; k++)
        if (p->ops[k].op == FZ_conv && s[p->nin + k].r == 5) c = p->nin + k;
    for (int i = -1; c >= 0 && i < p->nin && p->nop + 3 <= FZ_MAXOP; i++) {
        const int v = i < 0 ? c : i, at = p->nin + p->nop;
        if (s[v].r != 5 || s[v].d[1] != s[c].d[1] || numel(&s[v]) > 1 << 16 || (i >= 0 && rn(2))) continue;
        p->ops[p->nop++] = (fz_op){.op = rn(2) ? FZ_sigmoid : FZ_relu, .a = v, .b = -1};
        p->ops[p->nop++] = (fz_op){.op = rn(2) ? FZ_sum : FZ_mean, .a = at, .b = -1, .i = {2, 1}};
        p->ops[p->nop++] = (fz_op){.op = FZ_tanh, .a = at + 1, .b = -1};
    }
}

/* ---- program files ---- */
static void write_prog(FILE *f, const fz_prog *p)
{
    for (int k = 0; k < p->nin; k++) {
        fprintf(f, "in %d", p->inr[k]);
        for (int j = 0; j < p->inr[k]; j++) fprintf(f, " %lld", (long long)p->ind[k][j]);
        fprintf(f, "\n");
    }
    for (int k = 0; k < p->nop; k++) {
        const fz_op *o = &p->ops[k];
        fprintf(f, "op %s %d %d %d %d %d %d %.17g\n", fz_names[o->op], o->a, o->b, o->i[0], o->i[1], o->i[2], o->i[3], o->d);
    }
    if (p->grad) fprintf(f, "grad\n");
}
static int read_prog(const char *path, fz_prog *p)
{
    FILE *f = fopen(path, "r");
    char l[512], nm[32];
    if (!f) return -1;
    memset(p, 0, sizeof *p);
    while (fgets(l, sizeof l, f)) {
        fz_op o = {0};
        int r, n;
        if (!strncmp(l, "grad", 4)) p->grad = 1;
        else if (sscanf(l, "in %d%n", &r, &n) == 1 && r > 0 && r <= FZ_MAXR && p->nin < FZ_MAXIN && !p->nop) {
            char *q = l + n;
            p->inr[p->nin] = r;
            for (int j = 0; j < r; j++) p->ind[p->nin][j] = strtoll(q, &q, 10);
            p->nin++;
        } else if (sscanf(l, "op %31s %d %d %d %d %d %d %lf", nm, &o.a, &o.b, &o.i[0], &o.i[1], &o.i[2], &o.i[3], &o.d) == 8 &&
                   p->nop < FZ_MAXOP) {
            for (o.op = 0; o.op < FZ_NOPS && strcmp(fz_names[o.op], nm); o.op++) {}
            if (o.op == FZ_NOPS) return fclose(f), -1;
            p->ops[p->nop++] = o;
        }
    }
    fclose(f);
    fz_shape s[FZ_MAXIN + FZ_MAXOP];
    return p->nin ? shapes(p, s) : -1;
}

/* ---- running a program (in this process: the child's side) ---- */
static void *fz_calloc(size_t n, size_t s)
{
    void *p = calloc(n ? n : 1, s);
    if (!p) nwc_fail("fuzz: out of memory");
    return p;
}
static double jitter;   /* (judge's second reference run: every input value times 1 + jitter x u, u in [-1, 1) of its own) */
static float *input_data(const fz_shape *s, uint64_t k, int64_t *n)
{
    *n = numel(s);
    float *x = fz_calloc((size_t)*n, sizeof *x);
    for (int64_t j = 0; j < *n; j++) {
        double v = ((double)(nwc_hash(0xf022 + k, (uint64_t)j) >> 11) * 0x1p-53) * 4 - 2;
        if (jitter > 0) v *= 1 + jitter * (((double)(nwc_hash(0x7e11 + k, (uint64_t)j) >> 11) * 0x1p-53) * 2 - 1);
        x[j] = (float)v;
    }
    return x;
}
static nt pos(nt x) { return nt_adds(nt_mul(x, x), 0.5); }

/* runs p, writes the outputs to out (floats), returns their count */
static int64_t run_prog(const fz_prog *p, float *out, int64_t cap)
{
    fz_shape s[FZ_MAXIN + FZ_MAXOP];
    nt v[FZ_MAXIN + FZ_MAXOP], prm[FZ_MAXIN];
    int used[FZ_MAXIN + FZ_MAXOP] = {0};
    float *keep[FZ_MAXIN + 2 * FZ_MAXOP];
    int nkeep = 0;
    if (shapes(p, s)) nwc_fail("fuzz: the program is not well made");
    nt_step_begin();
    for (int k = 0; k < p->nin; k++) {
        int64_t n;
        float *x = input_data(&s[k], (uint64_t)k, &n);
        if (p->grad) {
            char nm[16];
            snprintf(nm, sizeof nm, "fz%d", k);
            prm[k] = v[k] = nt_param(nm, s[k].r, s[k].d);
            nt_param_set(v[k], x);
        } else v[k] = nt_input(NT_F32, s[k].r, s[k].d, x);
        keep[nkeep++] = x;
    }
    for (int k = 0; k < p->nop; k++) {
        const fz_op *o = &p->ops[k];
        const nt A = v[o->a], B = o->b >= 0 ? v[o->b] : A;
        const fz_shape *SA = &s[o->a];
        nt y = A;
        used[o->a] = 1;
        if (o->b >= 0) used[o->b] = 1;
        switch (o->op) {
        case FZ_neg: y = nt_neg(A); break;
        case FZ_exp: y = nt_exp(nt_clamp(A, -4, 4)); break;
        case FZ_log: y = nt_log(pos(A)); break;
        case FZ_sqrt: y = nt_sqrt(pos(A)); break;
        case FZ_rsqrt: y = nt_rsqrt(pos(A)); break;
        case FZ_recip: y = nt_recip(pos(A)); break;
        case FZ_relu: y = nt_relu(A); break;
        case FZ_sigmoid: y = nt_sigmoid(A); break;
        case FZ_tanh: y = nt_tanh(A); break;
        case FZ_gelu: y = nt_gelu_erf(A); break;
        case FZ_adds: y = nt_adds(A, o->d); break;
        case FZ_muls: y = nt_muls(A, o->d); break;
        case FZ_clamp: y = nt_clamp(A, -o->d, o->d + 0.1); break;
        case FZ_add: y = nt_add(A, B); break;
        case FZ_sub: y = nt_sub(A, B); break;
        case FZ_mul: y = nt_mul(A, B); break;
        case FZ_div: y = nt_div(A, pos(B)); break;
        case FZ_max: y = nt_max(A, B); break;
        case FZ_min: y = nt_min(A, B); break;
        case FZ_where: y = nt_where(nt_gt(A, B), A, B); break;
        case FZ_sum: y = nt_sum(A, (unsigned)o->i[0], o->i[1]); break;
        case FZ_amax: y = nt_amax(A, (unsigned)o->i[0], o->i[1]); break;
        case FZ_mean: y = nt_mean(A, (unsigned)o->i[0], o->i[1]); break;
        case FZ_softmax: y = nt_softmax(A, o->i[0]); break;
        case FZ_logsoftmax: y = nt_log_softmax(A, o->i[0]); break;
        case FZ_lse: y = nt_logsumexp(A, o->i[0], o->i[1]); break;
        case FZ_transpose: y = nt_transpose(A, o->i[0], o->i[1]); break;
        case FZ_flip: y = nt_flip(A, (unsigned)o->i[0] & ((1u << SA->r) - 1)); break;
        case FZ_slice: {
            int64_t a[FZ_MAXR] = {0}, b[FZ_MAXR];
            for (int j = 0; j < SA->r; j++) b[j] = SA->d[j];
            a[o->i[0]] = o->i[1], b[o->i[0]] = o->i[2];
            y = nt_slice(A, a, b);
            break;
        }
        case FZ_pad: {
            int64_t a[FZ_MAXR] = {0}, b[FZ_MAXR] = {0};
            a[o->i[0]] = o->i[1], b[o->i[0]] = o->i[2];
            y = nt_pad(A, a, b);
            break;
        }
        case FZ_concat: y = nt_concat(2, (nt[]){A, B}, o->i[0]); break;
        case FZ_merge: case FZ_split: y = nt_reshape(A, s[p->nin + k].r, s[p->nin + k].d); break;
        case FZ_expand: y = nt_expand(A, s[p->nin + k].r, s[p->nin + k].d); break;
        case FZ_matmul: {
            const fz_shape w = {2, {SA->d[SA->r - 1], o->i[0]}};
            int64_t n;
            float *x = input_data(&w, 100 + (uint64_t)k, &n);
            for (int64_t j = 0; j < n; j++) x[j] *= (float)(1 / sqrt((double)w.d[0]));
            keep[nkeep++] = x;
            y = nt_matmul(A, nt_input(NT_F32, 2, w.d, x));
            break;
        }
        case FZ_conv: {
            fz_shape w = {SA->r, {o->i[0], SA->d[1]}};
            int st[3], pd[3], dl[3];
            for (int j = 2; j < SA->r; j++) w.d[j] = o->i[1], st[j - 2] = o->i[2], pd[j - 2] = o->i[1] / 2, dl[j - 2] = 1;
            int64_t n;
            float *x = input_data(&w, 200 + (uint64_t)k, &n);
            for (int64_t j = 0; j < n; j++) x[j] *= (float)(1 / sqrt((double)(n / w.d[0])));
            keep[nkeep++] = x;
            y = nt_conv(A, nt_input(NT_F32, w.r, w.d, x), st, pd, dl, 1);
            break;
        }
        case FZ_lnorm: y = nt_layer_norm(A, nullptr, nullptr, 1e-5); break;
        case FZ_gnorm: y = nt_group_norm(A, o->i[0], nullptr, nullptr, 1e-5); break;
        }
        v[p->nin + k] = y;
    }
    /* the outputs: the leaves (and the inputs' gradients) */
    int64_t n = 0;
    nt loss = nullptr;
    for (int k = p->nin; k < p->nin + p->nop; k++) {
        if (used[k]) continue;
        if (n + numel(&s[k]) > cap) nwc_fail("fuzz: outputs too large");
        nt_out(v[k], out + n);
        n += numel(&s[k]);
        if (p->grad) {
            nt l = nt_mean_all(nt_mul(v[k], v[k]));
            loss = loss ? nt_add(loss, l) : l;
        }
    }
    if (p->grad && loss) {
        nt g[FZ_MAXIN];
        nt_grad(loss, p->nin, prm, g);
        for (int k = 0; k < p->nin; k++) {
            if (n + numel(&s[k]) > cap) nwc_fail("fuzz: outputs too large");
            nt_out(g[k], out + n);
            n += numel(&s[k]);
        }
    }
    nt_step_end();
    nt_free_all();
    for (int k = 0; k < nkeep; k++) free(keep[k]);
    return n;
}

/* ---- the parent's side ---- */
static float *shm;   /* [0]: count (as an int64 in the first 8 bytes), then the values */
static unsigned limit = 600;   /* (-w: seconds a run may take) */
static int here;   /* (nwc_fuzz_here: in this process, whose end a crash or an nwc_fail is) */
static int run_child(const fz_prog *p, int bk, int64_t *n, int quiet)
{
    if (here) {
        const int was = nwc_backend();
        if (bk >= 0) nwc_set_backend(bk);
        *n = run_prog(p, shm + 2, FZ_OUTCAP - 2);
        nwc_set_backend(was);
        return 0;
    }
    fflush(stdout), fflush(stderr);
    const pid_t c = fork();
    if (c < 0) nwc_fail("fuzz: fork");
    if (!c) {
        alarm(limit);
        if (quiet) {
            FILE *z = fopen("/dev/null", "w");
            if (z) dup2(fileno(z), 2);
        }
        if (bk >= 0) nwc_set_backend(bk);
        const int64_t m = run_prog(p, shm + 2, FZ_OUTCAP - 2);
        memcpy(shm, &m, sizeof m);
        fflush(stdout);
        _exit(0);
    }
    int st;
    while (waitpid(c, &st, 0) < 0) {}
    if (!WIFEXITED(st) || WEXITSTATUS(st)) return WIFSIGNALED(st) ? 128 + WTERMSIG(st) : WEXITSTATUS(st) ? WEXITSTATUS(st) : 1;
    memcpy(n, shm, sizeof *n);
    return 0;
}


/* the sizes of p's outputs, in run_prog's order (the leaves, then the inputs' gradients) */
static int out_sizes(const fz_prog *p, int64_t *sz)
{
    fz_shape s[FZ_MAXIN + FZ_MAXOP];
    int used[FZ_MAXIN + FZ_MAXOP] = {0}, n = 0;
    if (shapes(p, s)) return 0;
    for (int k = 0; k < p->nop; k++) {
        used[p->ops[k].a] = 1;
        if (p->ops[k].b >= 0) used[p->ops[k].b] = 1;
    }
    for (int k = p->nin; k < p->nin + p->nop; k++)
        if (!used[k]) sz[n++] = numel(&s[k]);
    if (p->grad && n)
        for (int k = 0; k < p->nin; k++) sz[n++] = numel(&s[k]);
    return n;
}

enum { FZ_AGREE, FZ_DIFFER, FZ_CRASH, FZ_INVALID };
static double tol, tol_conv;   /* (tol_conv: a program with a conv under NWC_ACT, whose operands it stores rounded) */
static float *refv;
static char why[300];
/* 0 agree, 1 the outputs differ, 2 the backend fails where the reference runs, 3 the reference cannot run it */
static int judge(const fz_prog *p, int quiet)
{
    int64_t nr, nb;
    const int rr = run_child(p, BK_REF, &nr, quiet);
    if (!rr) memcpy(refv, shm + 2, (size_t)nr * sizeof *refv);
    const int rb = rr ? 0 : run_child(p, -1, &nb, quiet);
    if (rr) return snprintf(why, sizeof why, "the reference fails (%d)", rr), FZ_INVALID;
    if (rb) return snprintf(why, sizeof why, "the backend fails (%d)", rb), FZ_CRASH;
    if (nb != nr) return snprintf(why, sizeof why, "%lld outputs, the reference %lld", (long long)nb, (long long)nr), FZ_DIFFER;
    double t = tol;
    for (int k = 0; k < p->nop; k++)
        if (p->ops[k].op == FZ_conv && tol_conv > t) t = tol_conv;
    /* an output's error against its scale: 1 + the largest |reference| of its tensor (a sum that cancels keeps the
       rounding of its terms: a bf16 conv's 0.073 for 0.092, where the terms are ~1) */
    int64_t sz[FZ_MAXIN + FZ_MAXOP], at = 0;
    const int no = out_sizes(p, sz);
    double *scale = fz_calloc((size_t)(nr ? nr : 1), sizeof *scale);
    for (int o = 0; o < no && at < nr; o++) {
        double m = 0;
        for (int64_t k = at; k < at + sz[o] && k < nr; k++)
            if (isfinite(refv[k]) && fabs(refv[k]) > m) m = fabs(refv[k]);
        for (int64_t k = at; k < at + sz[o] && k < nr; k++) scale[k] = 1 + m;
        at += sz[o];
    }
    for (int64_t k = at; k < nr; k++) scale[k] = 1 + fabs(refv[k]);
    /* the allowance: t x scale, or where the program is ill-conditioned (a gradient through x / (x^2 + 1/2) at its
       turning point, a layer norm of a nearly constant row: fuzz seeds 796, 819), twice what the reference itself
       moves when every input is moved by a relative +-t, the largest of that output tensor (asked only when an output
       is off by more than t x scale: the backend's operands are rounded by t at most, so a reference that moves more
       than that cannot tell a miscompile from rounding there; a miscompile's error is of the scale, far beyond it) */
    double *allow = fz_calloc((size_t)(nr ? nr : 1), sizeof *allow);
    float *bv = nullptr;
    for (int64_t k = 0; k < nr; k++) allow[k] = t * scale[k];
    int r = FZ_AGREE;
    for (int pass = 0; pass < 2; pass++) {
        r = FZ_AGREE;
        for (int64_t k = 0; k < nr; k++) {
            const double a = refv[k], b = bv ? bv[k] : shm[2 + k];
            const int fa = isfinite(a), fb = isfinite(b);
            if ((fa && fb && fabs(a - b) <= allow[k]) || (!fa && !fb && isnan(a) == isnan(b))) continue;
            snprintf(why, sizeof why, "output %lld: %.9g, the reference %.9g (scale %.3g, allowed %.3g)", (long long)k, b, a,
                     scale[k], allow[k]);
            r = FZ_DIFFER;
            break;
        }
        if (r == FZ_AGREE || pass) break;
        bv = fz_calloc((size_t)nr, sizeof *bv);   /* (the backend's outputs, before shm holds the second reference's) */
        memcpy(bv, shm + 2, (size_t)nr * sizeof *bv);
        int64_t nj;
        jitter = t;
        const int rj = run_child(p, BK_REF, &nj, quiet);
        jitter = 0;
        if (rj || nj != nr) break;
        at = 0;
        for (int o = 0; o <= no; o++) {
            const int64_t e = o < no ? at + sz[o] : nr;
            double m = 0;
            for (int64_t k = at; k < e && k < nr; k++)
                if (isfinite(refv[k]) && isfinite(shm[2 + k]) && fabs(shm[2 + k] - refv[k]) > m) m = fabs(shm[2 + k] - refv[k]);
            for (int64_t k = at; k < e && k < nr; k++)
                if (2 * m > allow[k]) allow[k] = 2 * m;
            at = e;
            if (at >= nr) break;
        }
    }
    free(bv);
    free(allow);
    free(scale);
    return r;
}

/* drop op k: its readers read its first operand instead, the later ops renumbered */
static void drop_op(fz_prog *p, int k)
{
    const int v = p->nin + k, to = p->ops[k].a;
    for (int j = k + 1; j < p->nop; j++) {
        fz_op *o = &p->ops[j];
        o->a = o->a == v ? to : o->a > v ? o->a - 1 : o->a;
        o->b = o->b == v ? to : o->b > v ? o->b - 1 : o->b;
    }
    memmove(&p->ops[k], &p->ops[k + 1], (size_t)(p->nop - k - 1) * sizeof *p->ops);
    p->nop--;
}

/* the smallest program that still fails as p does (cls) */
static void reduce(fz_prog *p, int cls)
{
    int tries = 0;
    for (int ch = 1; ch && tries < 400;) {
        ch = 0;
        for (int k = p->nop - 1; k >= 0 && p->nop > 1; k--) {   /* ops, the last first (fewer renumberings) */
            fz_prog q = *p;
            drop_op(&q, k);
            tries++;
            if (judge(&q, 1) == cls) *p = q, ch = 1;
        }
        for (int k = 0; k < p->nop; k++)   /* operands: an input instead */
            for (int w = 0; w < 2; w++)
                for (int i = 0; i < p->nin; i++) {
                    fz_prog q = *p;
                    int *x = w ? &q.ops[k].b : &q.ops[k].a;
                    if (*x < p->nin || *x == i) continue;
                    *x = i;
                    tries++;
                    if (judge(&q, 1) == cls) {
                        *p = q, ch = 1;
                        break;
                    }
                }
        for (int i = 0; i < p->nin; i++)   /* the inputs' dims halved */
            for (int j = 0; j < p->inr[i]; j++) {
                if (p->ind[i][j] < 2) continue;
                fz_prog q = *p;
                const int64_t d = q.ind[i][j], h = (d + 1) / 2;
                for (int t = 0; t < q.nin; t++)   /* (the dims that were the same in the other inputs too) */
                    if (q.ind[t][j] == d) q.ind[t][j] = h;
                tries++;
                if (judge(&q, 1) == cls) *p = q, ch = 1;
            }
        if (p->grad) {
            fz_prog q = *p;
            q.grad = 0;
            tries++;
            if (judge(&q, 1) == cls) *p = q, ch = 1;
        }
    }
}

/* (NWC_ACT=fp8 / mx4 store a conv's operands rounded, which the reference does not: grad_test's jit_vs_ref allows 2^-3 / 2^-1
   there; every program without a conv keeps tol) */
static double act_tol(void)
{
    const char *act = getenv("NWC_ACT");
    return act && !strcmp(act, "fp8") ? 0x1p-3 : act && !strcmp(act, "mx4") ? 0x1p-1 : 0;
}

/* a fixed set for the tests (gfuzz_test.c): the programs of n seeds, run in this process, nothing reduced; how many differ */
int nwc_fuzz_here(uint64_t seed, int n, int k, int grad, int cnet)
{
    int bad = 0;
    here = 1, tol = fmax(2e-4, 4 * nwc_gemm_eps()), tol_conv = act_tol();
    shm = fz_calloc(FZ_OUTCAP, sizeof *shm), refv = fz_calloc(FZ_OUTCAP, sizeof *refv);
    for (int i = 0; i < n; i++) {
        fz_prog p;
        gen(&p, seed + (uint64_t)i, k, grad, cnet);
        if (judge(&p, 1) == FZ_AGREE) continue;
        printf("  seed %llu: %s (nwc fuzz%s%s -k %d -n 1 -s %llu reduces it)\n", (unsigned long long)seed + (unsigned)i, why, cnet ? " -c" : "", grad == 2 ? " -g 2" : grad ? " -g" : "",
               k, (unsigned long long)seed + (unsigned)i);
        bad++;
    }
    free(shm), free(refv);
    shm = refv = nullptr, here = 0;
    return bad;
}

/* random programs on the GPU under plans that have to give the same bytes (a NaN's aside), at all memory or at six tenths of it, with one way of saving
   memory there (NWC_PLAN). how: how many maps were overlaid, or how many recomputed, in all. Returns how many comparisons failed */
extern int nwc_plan_last_over;
typedef struct { int over, less; const char *plan; } fz_arm;
static int64_t arm_run(const fz_prog *p, const fz_arm *a, int64_t less, float *o)
{
    if (a->over) unsetenv("NWC_MEM_OVER");
    else setenv("NWC_MEM_OVER", "0", 1);
    if (a->plan) setenv("NWC_PLAN", a->plan, 1);
    else unsetenv("NWC_PLAN");
    nt_set_vram(a->less ? less : -1), nwc_jit_reset();
    const int64_t m = run_prog(p, o, FZ_OUTCAP - 2);
    nt_set_vram(-1), unsetenv("NWC_PLAN"), unsetenv("NWC_MEM_OVER");
    return m;
}
/* arms in pairs: the second of each against the first. recompute: how counts recomputed buffers, else overlaid maps */
static int arm_pairs(uint64_t seed, int n, int k, int grad, int cnet, const fz_arm *arm, int narm, int recompute, int *how)
{
    int bad = 0;
    float *o[2] = {fz_calloc(FZ_OUTCAP, sizeof **o), fz_calloc(FZ_OUTCAP, sizeof **o)};
    setenv("NWC_MEM_OVER_MIN", "1", 1);
    /* (under NWC_ACT=fp8 / mx4 a budget not met otherwise is met by bf16 copies of f32 buffers, which change the values and say so: not here) */
    char *cmp = getenv("NWC_MEM_COMPRESS") ? strdup(getenv("NWC_MEM_COMPRESS")) : nullptr;
    setenv("NWC_MEM_COMPRESS", "0", 1);
    for (int i = 0; i < n; i++) {
        fz_prog p;
        gen(&p, seed + (uint64_t)i, k, grad, cnet);
        int64_t less = 0;
        for (int a = 0; a + 1 < narm; a += 2) {
            int64_t m[2];
            for (int q = 0; q < 2; q++) {
                m[q] = arm_run(&p, &arm[a + q], less, o[q]);
                const nt_mem_info t = nt_mem_last();
                if (!less) less = t.params + t.arena * 6 / 10 + 1;   /* (the first arm has all memory) */
                if (q) *how += recompute ? t.recompute : nwc_plan_last_over;
            }
            int64_t nd = m[0] != m[1], f = 0;
            for (int64_t j = 0; j < m[0] && m[0] == m[1]; j++)
                if (memcmp(&o[1][j], &o[0][j], 4) && !(isnan(o[1][j]) && isnan(o[0][j])) && !nd++) f = j;
            if (!nd) continue;
            printf("  seed %llu, %s, %s: %lld of %lld outputs differ, output %lld is %.9g, %.9g without\n", (unsigned long long)seed + (unsigned)i, recompute ? "recomputation" : "maps overlaid",
                   !arm[a + 1].less ? "all memory" : arm[a + 1].plan ? arm[a + 1].plan : "less memory", (long long)nd, (long long)m[0], (long long)f, (double)o[1][f], (double)o[0][f]);
            bad++;
        }
    }
    unsetenv("NWC_MEM_OVER_MIN");
    if (cmp) setenv("NWC_MEM_COMPRESS", cmp, 1), free(cmp);
    else unsetenv("NWC_MEM_COMPRESS");
    nwc_jit_reset();
    free(o[0]), free(o[1]);
    return bad;
}
/* maps of any size stored over their inputs where the planner may, against none: with all memory, and in less with either way of saving, the same in both */
int nwc_fuzz_over(uint64_t seed, int n, int k, int grad, int cnet, int *how)
{
    static const fz_arm arm[] = {{0, 0, nullptr}, {1, 0, nullptr}, {0, 1, "recompute"}, {1, 1, "recompute"}, {0, 1, "offload"}, {1, 1, "offload"}};
    return arm_pairs(seed, n, k, grad, cnet, arm, 6, 0, how);
}
/* recomputation in less memory against all memory, no map stored over an input in either */
int nwc_fuzz_recompute(uint64_t seed, int n, int k, int grad, int cnet, int *how)
{
    static const fz_arm arm[] = {{0, 0, nullptr}, {0, 1, "recompute"}};
    return arm_pairs(seed, n, k, grad, cnet, arm, 2, 1, how);
}

int nwc_fuzz_main(int argc, char **argv)
{
    int n = 100, k = 8, grad = 0, red = 1, cnet = 0;
    uint64_t seed = 1;
    const char *dir = ".", *replay = nullptr;
    tol = -1;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-s") && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "-k") && i + 1 < argc) k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) dir = argv[++i];
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) tol = atof(argv[++i]);
        else if (!strcmp(argv[i], "-g")) grad = i + 1 < argc && !strcmp(argv[i + 1], "2") ? (i++, 2) : 1;
        else if (!strcmp(argv[i], "-c")) cnet = 1;
        else if (!strcmp(argv[i], "-w") && i + 1 < argc) limit = (unsigned)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-reduce")) red = 0;
        else if (!strcmp(argv[i], "--replay") && i + 1 < argc) replay = argv[++i];
        else return fprintf(stderr, "usage: nwc fuzz [-n N] [-s SEED] [-k OPS] [-o DIR] [-t TOL] [-g [2]] [-c] [-w SECONDS] [--no-reduce] [--replay FILE]\n"), 2;
    }
    if (k < 1) k = 1;
    if (k > FZ_MAXOP) k = FZ_MAXOP;
    shm = mmap(nullptr, FZ_OUTCAP * sizeof(float), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    refv = fz_calloc(FZ_OUTCAP, sizeof *refv);
    if (shm == MAP_FAILED) nwc_fail("fuzz: mmap");
    /* (the GEMM's epsilon is the backend's: asked in a child, which may touch the GPU, the parent never does) */
    if (tol < 0) {
        fflush(stdout);
        const pid_t c = fork();
        if (!c) {
            double e = nwc_gemm_eps();
            memcpy(shm, &e, sizeof e);
            _exit(0);
        }
        int st;
        double e = 0;
        waitpid(c, &st, 0);
        if (WIFEXITED(st) && !WEXITSTATUS(st)) memcpy(&e, shm, sizeof e);
        tol = fmax(2e-4, 4 * e);
    }
    tol_conv = act_tol();
    if (replay) {
        fz_prog p;
        if (read_prog(replay, &p)) return fprintf(stderr, "nwc fuzz: %s: not a program\n", replay), 2;
        const int r = judge(&p, 0);
        printf("%s: %s%s%s\n", replay, r == FZ_AGREE ? "agree" : r == FZ_DIFFER ? "differ" : r == FZ_CRASH ? "the backend fails" : "invalid",
               r ? ": " : "", r ? why : "");
        return r == FZ_AGREE ? 0 : r == FZ_INVALID ? 2 : 1;
    }
    {
        /* the backend must run the least program (one input, its neg): else every program would "fail" the same way
           (no JIT compiler: NWC_MCC unset; no GPU), and be reduced to one op, a thousand times */
        fz_prog t = {.nin = 1, .nop = 1, .inr = {2}, .ind = {{2, 3}}, .ops = {{.op = FZ_neg, .a = 0, .b = -1}}};
        const int r = judge(&t, 0);
        if (r != FZ_AGREE) return fprintf(stderr, "nwc fuzz: the backend cannot run one neg: %s\n", why), 2;
    }
    int cnt[4] = {0};
    for (int i = 0; i < n; i++) {
        fz_prog p;
        const uint64_t s = seed + (uint64_t)i;
        gen(&p, s, k, grad, cnet);
        const int r = judge(&p, 1);
        cnt[r]++;
        if (r == FZ_AGREE) continue;
        if (r == FZ_INVALID) {   /* (the generator's fault: shown, not reduced) */
            printf("seed %llu: invalid: %s\n", (unsigned long long)s, why);
            continue;
        }
        char path[1024];
        snprintf(path, sizeof path, "%s/fz-%llu.txt", dir, (unsigned long long)s);
        FILE *f = fopen(path, "w");
        if (f) write_prog(f, &p), fclose(f);
        printf("seed %llu: %s: %s (%d ops)\n", (unsigned long long)s, r == FZ_DIFFER ? "differ" : "the backend fails", why, p.nop);
        if (red) {
            reduce(&p, r);
            judge(&p, 1);
            snprintf(path, sizeof path, "%s/fz-%llu.min.txt", dir, (unsigned long long)s);
            if ((f = fopen(path, "w"))) write_prog(f, &p), fclose(f);
            printf("  reduced to %d ops (%s): %s\n", p.nop, path, why);
            write_prog(stdout, &p);
        }
        fflush(stdout);
    }
    printf("fuzz: %d programs: %d agree, %d differ, %d the backend fails, %d invalid (tolerance %.1e, with a conv %.1e)\n", n,
           cnt[0], cnt[1], cnt[2], cnt[3], tol, fmax(tol, tol_conv));
    return cnt[1] || cnt[2] ? 1 : 0;
}
