/* Optimisers and EMA, written as nt_* graphs so the update is compiled with the step. Values that change from step to
   step (the bias corrections) are inputs, not constants, so every step has the same graph. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/nwc.h"

/* (named for a frozen program, src/freeze.c: it computes them from its own step count) */
static nt scalar(const char *name, double v)
{
    const float f = (float)v;
    nt t = nt_input(NT_F32, 0, nullptr, &f);
    nt_name(t, name);
    return t;
}

static nt like(const char *suffix, nt p)
{
    char name[256];
    snprintf(name, sizeof name, "%s.%s", p->name ? p->name : "", suffix);
    return nt_state(name, nt_rank(p), p->shape);
}

/* ---- 8-bit AdamW states (NWC_ADAMW8=1): each parameter of whole blocks of OPT8_B elements (at least 4) keeps m and v as u8
   codes with an f32 scale a block (its largest |m|, its largest v): 2 bytes an element and 8 a block instead of 8. The codes
   are logarithmic, 8 to an octave, so every value keeps its relative precision (within 4.4%) however small against its
   block's largest: |m| / s = 2^(-k/8), k 0..126 (127: zero), the sign in bit 7; v / s = 2^(-k/8), k 0..254 (255: zero) -
   down to 1.8e-5 and 2.8e-10 of the block's largest. (A linear or power code lost a 0.01 gradient beside a 3 in its block:
   the parameter off its f32 reference by 25% of its movement.) A step decodes them, updates in f32 (the update uses the f32
   values), and encodes them with the new blocks' scales, rounded to the nearest level in log2 ---- */
enum { OPT8_B = 256 };
static int opt8_on(void) { const char *e = getenv("NWC_ADAMW8"); return e && strcmp(e, "0"); }
static int opt8_ok(nt p) { return nwc_numel(p) % OPT8_B == 0 && nwc_numel(p) >= 4 * OPT8_B; }
static nt state8(const char *suffix, nt p, int scale)
{
    char name[256];
    snprintf(name, sizeof name, "%s.%s", p->name ? p->name : "", suffix);
    const int64_t nb = nwc_numel(p) / OPT8_B;
    return scale ? nt_state(name, 2, (int64_t[]){nb, 1}) : nt_state_dt(name, NT_U8, 2, (int64_t[]){nb, OPT8_B});
}
/* the level of x / s in 0..1: k = round(-8 log2(x / s)), zk (zero) under the last level's half step */
static nt lev(nt x, nt s, int zk)
{
    nt k = nt_floor(nt_adds(nt_muls(nt_log(nt_adds(nt_div(x, s), 1e-38)), -8 / M_LN2), 0.5));
    return nt_clamp(k, 0, zk);
}
static nt mag(nt k, int zk) { return nt_where(nt_lt(k, nt_const(zk)), nt_exp(nt_muls(k, -M_LN2 / 8)), nt_const(0)); }
static nt dec_m(nt c, nt s)
{
    nt f = nt_cast(c, NT_F32), neg = nt_lt(nt_const(127.5), f), k = nt_where(neg, nt_adds(f, -128), f);
    nt a = nt_mul(s, mag(k, 127));
    return nt_where(neg, nt_neg(a), a);
}
static nt dec_v(nt c, nt s) { return nt_mul(s, mag(nt_cast(c, NT_F32), 255)); }
/* x [nb][B] -> its codes and scales assigned */
static void enc_m(nt x, nt c, nt sc)
{
    nt s = nt_adds(nt_amax(nt_abs(x), 2u, 1), 1e-30), k = lev(nt_abs(x), s, 127);
    nt_assign(c, nt_where(nt_lt(x, nt_const(0)), nt_adds(k, 128), k)), nt_assign(sc, s);
}
static void enc_v(nt x, nt c, nt sc)
{
    nt s = nt_adds(nt_amax(x, 2u, 1), 1e-30);
    nt_assign(c, lev(x, s, 255)), nt_assign(sc, s);
}

/* ---- bf16 master weights (NWC_MASTER_BF16=1 at nt_opt_init): a parameter of at least MBF_MIN elements is stored as bf16
   (nt_param_bf16) and its new value rounded to bf16 stochastically: up with the probability of its distance from the bf16 below,
   so the rounding is unbiased and an update smaller than a bf16 step still moves the weight on average (nearest would drop it).
   w's binade [2^e, 2^(e+1)) has bf16 step ulp = 2^(e-7): q = w / ulp is exact (a power of 2), w rounds to (floor(q) + (u < q -
   floor(q))) ulp, an integer of at most 8 bits times ulp, so exactly a bf16 the store keeps as it is. 2^e from the log, made exact
   by a bf16 rounding and corrected by one binade where the log is off at a power of 2. u uniform in [0, 1): a per-element uniform of
   a fixed seed shifted by one uniform of the step (the input opt.srs) modulo 1, so every step's is uniform and independent of the
   step before ---- */
enum { MBF_MIN = 1024 };
static int mbf_on(void) { const char *e = getenv("NWC_MASTER_BF16"); return e && strcmp(e, "0"); }
static nt srs_cur;   /* (this step's shift) */
static nt sr_bf16(nt w, nt u)
{
    nt a = nt_max(nt_abs(w), nt_const(0x1p-126)), e = nt_floor(nt_muls(nt_log(a), 1 / M_LN2));
    nt pw = nt_quant(nt_exp(nt_muls(e, M_LN2)), NT_FMT_BF16), ip = nt_quant(nt_exp(nt_muls(e, -M_LN2)), NT_FMT_BF16);
    nt hi = nt_lt(a, pw);   /* (the log above: one binade down) */
    pw = nt_where(hi, nt_muls(pw, 0.5), pw), ip = nt_where(hi, nt_muls(ip, 2), ip);
    nt lo = nt_le(nt_muls(pw, 2), a);   /* (below: one up) */
    pw = nt_where(lo, nt_muls(pw, 2), pw), ip = nt_where(lo, nt_muls(ip, 0.5), ip);
    nt q = nt_muls(nt_mul(w, ip), 128), f = nt_floor(q);   /* (w ip first: ip 128 overflows to inf below 2^-120, and a zero weight - a
                                                              zero-initialised projection - became 0 inf = NaN; both products exact) */
    return nt_mul(nt_add(f, nt_cast(nt_lt(u, nt_sub(q, f)), NT_F32)), nt_muls(pw, 1.0 / 128));
}
static void pset(nt_opt *o, int i, nt v)
{
    nt p = o->p[i];
    if (o->mbf && nt_param_is_bf16(p)) {
        nt r = nt_add(nt_rand(nt_rank(p), p->shape, nwc_hash(0x6266313673726e64ull, (uint64_t)i)), srs_cur);
        v = sr_bf16(v, nt_sub(r, nt_floor(r)));
    }
    nt_assign(p, v);
}

void nt_opt_init(nt_opt *o, int kind, int n, const nt *params)
{
    memset(o, 0, sizeof *o);
    o->kind = kind, o->n = n;
    o->lr = 1e-3, o->adam_lr = 1e-3, o->beta1 = 0.9, o->beta2 = 0.999, o->eps = 1e-8;
    if (kind == NT_MUON || kind == NT_NORMUON) o->momentum = 0.95;
    if (kind == NT_NORMUON) o->beta2 = 0.99;
    o->p = calloc((size_t)n, sizeof *o->p), o->m = calloc((size_t)n, sizeof *o->m), o->v = calloc((size_t)n, sizeof *o->v);
    o->r = calloc((size_t)n, sizeof *o->r);
    if (!o->p || !o->m || !o->v || !o->r) nwc_fail("out of memory");
    if (kind == NT_ADAMW && opt8_on()) {
        o->bits = 8, o->ms = calloc((size_t)n, sizeof *o->ms), o->vs = calloc((size_t)n, sizeof *o->vs);
        if (!o->ms || !o->vs) nwc_fail("out of memory");
    }
    o->mbf = mbf_on();
    for (int i = 0; i < n; i++) {
        o->p[i] = params[i];
        if (o->mbf && nwc_numel(params[i]) >= MBF_MIN) nt_param_bf16(params[i]);
        const int mat = nt_rank(params[i]) >= 2;
        if (o->bits == 8 && opt8_ok(params[i])) {
            o->m[i] = state8("m8", params[i], 0), o->ms[i] = state8("m8s", params[i], 1);
            o->v[i] = state8("v8", params[i], 0), o->vs[i] = state8("v8s", params[i], 1);
            continue;
        }
        o->m[i] = like("m", params[i]);
        if (kind == NT_ADAMW || ((kind == NT_MUON || kind == NT_NORMUON) && !mat)) o->v[i] = like("v", params[i]);
        if (kind == NT_NORMUON && mat) {
            char name[256];
            snprintf(name, sizeof name, "%s.e", params[i]->name ? params[i]->name : "");
            o->v[i] = nt_state(name, 1, params[i]->shape);   /* the row EMAs [Co] */
            snprintf(name, sizeof name, "%s.gv", params[i]->name ? params[i]->name : "");
            o->r[i] = nt_state(name, 0, nullptr);
        }
    }
}

/* Muon for one matrix parameter (rank >= 2 viewed as [Co][K], Co = shape[0]); follows ufsm nn_muon (~/ufsm/src/nn_opt.cu):
   mom = beta mom + g; X = g + beta mom (nesterov); X /= |X|_F + 1e-7; 5 Newton-Schulz iterations with the modded-nanogpt
   coefficients (A = X X^T, B = b A + c A A, X = a X + B X); p = p (1 - lr wd) - lr sqrt(max(1, Co/K)) X. */
static void muon_step(nt_opt *o, int i, nt g, nt lr)
{
    nt p = o->p[i];
    int64_t n = 1;
    for (int d = 0; d < nt_rank(p); d++) n *= p->shape[d];
    const int64_t co = p->shape[0], k = n / co;
    const double beta = o->momentum;
    nt gm = nt_reshape(g, 2, (int64_t[]){co, k}), mo = nt_reshape(o->m[i], 2, (int64_t[]){co, k});
    nt mom = nt_add(nt_muls(mo, beta), gm);
    nt_assign(o->m[i], nt_reshape(mom, nt_rank(p), p->shape));
    nt x = nt_add(gm, nt_muls(mom, beta));
    x = nt_div(x, nt_adds(nt_sqrt(nt_sum_all(nt_square(x))), 1e-7));
    const double a = 3.4445, b = -4.7750, c = 2.0315;
    for (int it = 0; it < 5; it++) {
        nt A = nt_matmul(x, nt_transpose(x, 0, 1));
        nt B = nt_add(nt_muls(A, b), nt_muls(nt_matmul(A, A), c));
        x = nt_add(nt_muls(x, a), nt_matmul(B, x));
    }
    const double scale = sqrt(fmax(1.0, (double)co / (double)k));
    nt pf = p;
    if (o->wd != 0) pf = nt_sub(p, nt_mul(nt_muls(lr, o->wd), p));
    pset(o, i, nt_sub(pf, nt_mul(nt_muls(lr, scale), nt_reshape(x, nt_rank(p), p->shape))));
}

/* NorMuon's (and Muon's, below) five Newton-Schulz iterations (X = a X + (b A + c A A) X, A = X X^T) on n matrices X_0 = sc[i] x[i] [Co][K], in
   place (x[i] becomes X_5). The scale sc (1 / (|x|_F + 1e-7)) is applied to the Co x Co factors, never to x itself: x X^T
   scaled by sc^2, the first left factor by sc, so no normalised copy of x is written.
   A matrix of at most NS_GRAM rows and K >= 3 Co takes them in the Gram space (every A_t and the polynomials of it commute):
   A_0 = X X^T, then per iteration B = b A + c A A, Q <- (a I + B) Q, A <- (a I + B) A (a I + B) (as C = a A + B A,
   A = a C + B C), and X_5 = Q X_0: two Co x Co x K products, the rest Co x Co, all in f32 (the Gram form amplifies
   rounding: with bf16 operands Q X_0 is off by ~5%, in f32 by ~1e-5, where the X-space iteration in bf16 is ~1e-3 - 1e-2).
   Those Co x Co iterations run batched, the matrices zero-padded to the largest Co (a zero row block stays zero: B = 0
   there, and the padding of Q is sliced off). The others (Co > NS_GRAM: the up-convs, K ~ 4 Co) iterate in X space
   (NWC_GEMM's precision) as X <- (a I + B) X: one product, the a X term folded into the Co x Co factor (no K-wide map).
   NWC_NS_GRAM=0: all in X space.
   any (Muon): matrices of every shape. One of more rows than columns is iterated as its transpose (X p(X^T X) = p(X X^T) X, the
   factors K x K: an up-conv's 1024 x 160 made products of 1024^3 before), and the Gram space takes all of at most NS_GRAM rows or columns. */
enum { NS_GRAM = 192 };
static nt eye(int64_t n, int rank)
{
    nt I = nt_cast(nt_eq(nt_reshape(nt_arange(n), 2, (int64_t[]){n, 1}), nt_reshape(nt_arange(n), 2, (int64_t[]){1, n})), NT_F32);
    return rank == 2 ? I : nt_reshape(I, 3, (int64_t[]){1, n, n});
}
static void newton_schulz(int n, nt *x, const nt *sc, int any)
{
    const double a = 3.4445, b = -4.7750, c = 2.0315;
    const char *e = getenv("NWC_NS_GRAM");
    const int gram = !(e && !strcmp(e, "0"));
    int *gi = malloc(sizeof *gi * (size_t)(n + 1)), ng = 0;
    char *tall = calloc((size_t)n + 1, 1);
    int64_t cp = 0;
    for (int i = 0; i < n; i++) {
        if (any && x[i]->shape[0] > x[i]->shape[1]) tall[i] = 1, x[i] = nt_transpose(x[i], 0, 1);
        const int64_t co = x[i]->shape[0], k = x[i]->shape[1];
        if (gram && co <= NS_GRAM && (any || (k >= 3 * co && co > 1))) {
            gi[ng++] = i;
            if (co > cp) cp = co;
            continue;
        }
        nt X = x[i], I = eye(co, 2);
        for (int it = 0; it < 5; it++) {
            nt A = nt_matmul(X, nt_transpose(X, 0, 1));
            nt B = nt_add(nt_muls(A, b), nt_muls(nt_matmul(A, A), c));
            if (!it) {   /* (X_0 = sc x: A = sc^2 x x^T, its square sc^4 ..., and the factor times sc) */
                nt s2 = nt_square(sc[i]);
                B = nt_add(nt_mul(nt_muls(A, b), s2), nt_mul(nt_muls(nt_matmul(A, A), c), nt_square(s2)));
                X = nt_matmul(nt_mul(nt_add(nt_muls(I, a), B), sc[i]), X);
            } else X = nt_matmul(nt_add(nt_muls(I, a), B), X);
        }
        x[i] = X;
    }
    if (ng) {
        nt *a0 = malloc(sizeof *a0 * (size_t)ng);
        for (int j = 0; j < ng; j++) {
            nt X = x[gi[j]];
            const int64_t co = X->shape[0];
            nt A = nt_mul(nt_matmul_f32(X, nt_transpose(X, 0, 1)), nt_square(sc[gi[j]]));
            if (co < cp) A = nt_pad(A, (int64_t[]){0, 0}, (int64_t[]){cp - co, cp - co});
            a0[j] = nt_reshape(A, 3, (int64_t[]){1, cp, cp});
        }
        nt A = ng > 1 ? nt_concat(ng, a0, 0) : a0[0], Q = nullptr;
        free(a0);
        nt I = eye(cp, 3);
        for (int it = 0; it < 5; it++) {
            nt B = nt_add(nt_muls(A, b), nt_muls(nt_matmul_f32(A, A), c));
            Q = it ? nt_add(nt_muls(Q, a), nt_matmul_f32(B, Q)) : nt_add(nt_muls(I, a), B);
            if (it < 4) {
                nt C = nt_add(nt_muls(A, a), nt_matmul_f32(B, A));
                A = nt_add(nt_muls(C, a), nt_matmul_f32(B, C));
            }
        }
        for (int j = 0; j < ng; j++) {
            nt X = x[gi[j]];
            const int64_t co = X->shape[0];
            nt q = nt_reshape(nt_slice(Q, (int64_t[]){j, 0, 0}, (int64_t[]){j + 1, co, co}), 2, (int64_t[]){co, co});
            x[gi[j]] = nt_matmul_f32(nt_mul(q, sc[gi[j]]), X);
        }
    }
    for (int i = 0; i < n; i++)
        if (tall[i]) x[i] = nt_transpose(x[i], 0, 1);
    free(gi), free(tall);
}
/* muon_step for all matrices at once, their iterations together (newton_schulz): the same update. The winding net's 77 matrices took 1045 products
   of 15 a matrix, one after the other */
static void muon_all(nt_opt *o, const nt *g, nt lr)
{
    nt *x = malloc(sizeof *x * 2 * (size_t)(o->n + 1)), *sc = x + o->n + 1;
    int *mi = malloc(sizeof *mi * (size_t)(o->n + 1)), nm = 0;
    for (int i = 0; i < o->n; i++) {
        nt p = o->p[i];
        if (nt_rank(p) < 2) continue;
        nt mom = nt_add(nt_muls(o->m[i], o->momentum), g[i]);
        nt_assign(o->m[i], mom);
        x[nm] = nt_reshape(nt_add(g[i], nt_muls(mom, o->momentum)), 2, (int64_t[]){p->shape[0], nt_numel(p) / p->shape[0]});
        sc[nm] = nt_recip(nt_adds(nt_sqrt(nt_sum_all(nt_square(x[nm]))), 1e-7)), mi[nm++] = i;
    }
    newton_schulz(nm, x, sc, 1);
    for (int j = 0; j < nm; j++) {
        nt p = o->p[mi[j]];
        const double co = (double)p->shape[0], k = (double)nt_numel(p) / co;
        nt pf = o->wd != 0 ? nt_sub(p, nt_mul(nt_muls(lr, o->wd), p)) : p;
        pset(o, mi[j], nt_sub(pf, nt_mul(nt_muls(lr, sqrt(fmax(1.0, co / k))), nt_reshape(x[j], nt_rank(p), p->shape))));
    }
    free(x), free(mi);
}

/* NorMuon for one matrix (ultra opt.c normuon / pc_grad, kind 1): see nt.h. c2 = 1 / (1 - beta2^t). Before the
   Newton-Schulz iterations (all matrices' at once: newton_schulz): the momentum (in the parameter's shape, so the kernel
   of x stores it as a further output), x = g + beta mom, |x|_F^2 (*ssp) and the scale 1 / (|x|_F + 1e-7) (*scp) */
static nt normuon_pre(nt_opt *o, int i, nt g, nt *ssp, nt *scp)
{
    nt p = o->p[i];
    const int64_t co = p->shape[0], k = nt_numel(p) / co;
    if (co > k) nwc_fail("NT_NORMUON: %s has more rows (%lld) than columns (%lld)", p->name ? p->name : "?", (long long)co, (long long)k);
    const double beta = o->momentum;
    nt mom = nt_add(nt_muls(o->m[i], beta), g);
    nt_assign(o->m[i], mom);
    nt x = nt_reshape(nt_add(g, nt_muls(mom, beta)), 2, (int64_t[]){co, k});
    nt ss = *ssp = nt_sum_all(nt_square(x));
    *scp = nt_recip(nt_adds(nt_sqrt(ss), 1e-7));
    return x;
}
static void normuon_step(nt_opt *o, int i, nt g, nt x, nt ss, nt lr, nt c2)
{
    nt p = o->p[i];
    const int64_t co = p->shape[0], k = nt_numel(p) / co;
    const double beta = o->momentum, b2 = o->beta2;
    nt pw = nt_mean(nt_square(x), 2, 0);                                          /* [Co] row mean squares */
    nt e = nt_add(o->v[i], nt_muls(nt_sub(pw, o->v[i]), 1 - beta));               /* EMA 0.95 (the momentum's), no bias correction */
    nt_assign(o->v[i], e);
    nt h = nt_rsqrt(nt_max(e, nt_const(1e-20)));
    nt post = nt_sum_all(nt_mul(nt_muls(pw, (double)k), nt_square(h)));
    nt live = nt_sum_all(nt_cast(nt_gt(pw, nt_const(0)), NT_F32));
    nt sc = nt_sqrt(nt_div(nt_muls(live, (double)k), nt_max(post, nt_const(1e-30))));   /* element RMS 1 over the live rows */
    nt W = nt_reshape(p, 2, (int64_t[]){co, k});
    nt mu = nt_mean(W, 2, 0);                                                     /* [Co] population std of each row, one pass */
    nt sd = nt_sqrt(nt_max(nt_sub(nt_mean(nt_square(W), 2, 0), nt_square(mu)), nt_const(0)));
    nt gv = nt_add(nt_muls(o->r[i], b2), nt_muls(nt_sum_all(nt_square(g)), 1 - b2));
    nt_assign(o->r[i], gv);
    nt q = nt_min(nt_const(1), nt_muls(nt_sqrt(nt_div(ss, nt_max(nt_mul(gv, c2), nt_const(1e-30)))), 1 - beta));
    nt f = nt_reshape(nt_mul(nt_mul(h, sd), nt_mul(sc, q)), 2, (int64_t[]){co, 1});
    pset(o, i, nt_sub(p, nt_mul(lr, nt_reshape(nt_mul(x, f), nt_rank(p), p->shape))));
}

void nt_opt_step(nt_opt *o, const nt *g)
{
    o->t++;
    nt lr = scalar("opt.lr", o->lr);
    if (o->mbf) srs_cur = scalar("opt.srs", (double)(nwc_hash(0x737273ull, (uint64_t)o->t) >> 40) * 0x1p-24);
    if (o->kind == NT_SGD) {
        for (int i = 0; i < o->n; i++) {
            nt d = g[i];
            if (o->momentum != 0) {
                d = nt_add(nt_muls(o->m[i], o->momentum), g[i]);
                nt_assign(o->m[i], d);
            }
            nt p = o->p[i];
            if (o->wd != 0) p = nt_sub(p, nt_mul(nt_muls(lr, o->wd), p));
            pset(o, i, nt_sub(p, nt_mul(lr, d)));
        }
        return;
    }
    const double b1 = o->beta1, b2 = o->beta2;
    nt c1 = scalar("opt.c1", 1.0 / (1.0 - pow(b1, (double)o->t))), c2 = scalar("opt.c2", 1.0 / (1.0 - pow(b2, (double)o->t)));
    nt alr = o->kind == NT_MUON || o->kind == NT_NORMUON ? scalar("opt.adam_lr", o->adam_lr) : lr;
    if (o->kind == NT_NORMUON) {   /* the matrices: Newton-Schulz on all of them together */
        nt *x = malloc(sizeof *x * 3 * (size_t)(o->n + 1)), *ss = x + o->n + 1, *sc = ss + o->n + 1;
        int *mi = malloc(sizeof *mi * (size_t)(o->n + 1)), nm = 0;
        for (int i = 0; i < o->n; i++)
            if (nt_rank(o->p[i]) >= 2) mi[nm] = i, x[nm] = normuon_pre(o, i, g[i], &ss[nm], &sc[nm]), nm++;
        newton_schulz(nm, x, sc, 0);
        for (int j = 0; j < nm; j++) normuon_step(o, mi[j], g[mi[j]], x[j], ss[j], lr, c2);
        free(x), free(mi);
    }
    const char *me = getenv("NWC_NS_GRAM");
    const int mall = o->kind == NT_MUON && !(me && !strcmp(me, "0"));   /* (0: a matrix at a time in X space, as before) */
    if (mall) muon_all(o, g, lr);
    for (int i = 0; i < o->n; i++) {
        if (o->kind == NT_MUON && nt_rank(o->p[i]) >= 2) {
            if (!mall) muon_step(o, i, g[i], lr);
            continue;
        }
        if (o->kind == NT_NORMUON && nt_rank(o->p[i]) >= 2) continue;
        nt m, v;
        if (o->ms && o->ms[i]) {   /* (8-bit: decoded, updated, encoded again; the update below from the f32 values) */
            const int64_t nb = nwc_numel(o->p[i]) / OPT8_B;
            nt gb = nt_reshape(g[i], 2, (int64_t[]){nb, OPT8_B});
            nt mb = nt_add(nt_muls(dec_m(o->m[i], o->ms[i]), b1), nt_muls(gb, 1 - b1));
            nt vb = nt_add(nt_muls(dec_v(o->v[i], o->vs[i]), b2), nt_muls(nt_square(gb), 1 - b2));
            enc_m(mb, o->m[i], o->ms[i]), enc_v(vb, o->v[i], o->vs[i]);
            m = nt_reshape(mb, nt_rank(o->p[i]), o->p[i]->shape), v = nt_reshape(vb, nt_rank(o->p[i]), o->p[i]->shape);
        } else {
            m = nt_add(nt_muls(o->m[i], b1), nt_muls(g[i], 1 - b1));
            v = nt_add(nt_muls(o->v[i], b2), nt_muls(nt_square(g[i]), 1 - b2));
            nt_assign(o->m[i], m), nt_assign(o->v[i], v);
        }
        nt u = nt_div(nt_mul(m, c1), nt_adds(nt_sqrt(nt_mul(v, c2)), o->eps));
        if (o->wd != 0) u = nt_add(u, nt_muls(o->p[i], o->wd));
        pset(o, i, nt_sub(o->p[i], nt_mul(alr, u)));
    }
}

void nt_opt_free(nt_opt *o)
{
    free(o->p), free(o->m), free(o->v), free(o->r), free(o->ms), free(o->vs);
    memset(o, 0, sizeof *o);
}

void nt_ema(int n, const nt *params, const nt *avg, double decay)
{
    for (int i = 0; i < n; i++) nt_assign(avg[i], nt_add(nt_muls(avg[i], decay), nt_muls(params[i], 1 - decay)));
}
