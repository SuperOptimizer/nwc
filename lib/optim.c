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

void nt_opt_init(nt_opt *o, int kind, int n, const nt *params)
{
    memset(o, 0, sizeof *o);
    o->kind = kind, o->n = n;
    o->lr = 1e-3, o->adam_lr = 1e-3, o->beta1 = 0.9, o->beta2 = 0.999, o->eps = 1e-8;
    if (kind == NT_MUON) o->momentum = 0.95;
    o->p = calloc((size_t)n, sizeof *o->p), o->m = calloc((size_t)n, sizeof *o->m), o->v = calloc((size_t)n, sizeof *o->v);
    if (!o->p || !o->m || !o->v) nwc_fail("out of memory");
    for (int i = 0; i < n; i++) {
        o->p[i] = params[i];
        o->m[i] = like("m", params[i]);
        if (kind == NT_ADAMW || (kind == NT_MUON && nt_rank(params[i]) < 2)) o->v[i] = like("v", params[i]);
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
    nt_assign(p, nt_sub(pf, nt_mul(nt_muls(lr, scale), nt_reshape(x, nt_rank(p), p->shape))));
}

void nt_opt_step(nt_opt *o, const nt *g)
{
    o->t++;
    nt lr = scalar("opt.lr", o->lr);
    if (o->kind == NT_SGD) {
        for (int i = 0; i < o->n; i++) {
            nt d = g[i];
            if (o->momentum != 0) {
                d = nt_add(nt_muls(o->m[i], o->momentum), g[i]);
                nt_assign(o->m[i], d);
            }
            nt p = o->p[i];
            if (o->wd != 0) p = nt_sub(p, nt_mul(nt_muls(lr, o->wd), p));
            nt_assign(o->p[i], nt_sub(p, nt_mul(lr, d)));
        }
        return;
    }
    const double b1 = o->beta1, b2 = o->beta2;
    nt c1 = scalar("opt.c1", 1.0 / (1.0 - pow(b1, (double)o->t))), c2 = scalar("opt.c2", 1.0 / (1.0 - pow(b2, (double)o->t)));
    nt alr = o->kind == NT_MUON ? scalar("opt.adam_lr", o->adam_lr) : lr;
    for (int i = 0; i < o->n; i++) {
        if (o->kind == NT_MUON && nt_rank(o->p[i]) >= 2) {
            muon_step(o, i, g[i], lr);
            continue;
        }
        nt m = nt_add(nt_muls(o->m[i], b1), nt_muls(g[i], 1 - b1));
        nt v = nt_add(nt_muls(o->v[i], b2), nt_muls(nt_square(g[i]), 1 - b2));
        nt_assign(o->m[i], m), nt_assign(o->v[i], v);
        nt u = nt_div(nt_mul(m, c1), nt_adds(nt_sqrt(nt_mul(v, c2)), o->eps));
        if (o->wd != 0) u = nt_add(u, nt_muls(o->p[i], o->wd));
        nt_assign(o->p[i], nt_sub(o->p[i], nt_mul(alr, u)));
    }
}

void nt_opt_free(nt_opt *o)
{
    free(o->p), free(o->m), free(o->v);
    memset(o, 0, sizeof *o);
}

void nt_ema(int n, const nt *params, const nt *avg, double decay)
{
    for (int i = 0; i < n; i++) nt_assign(avg[i], nt_add(nt_muls(avg[i], decay), nt_muls(params[i], 1 - decay)));
}
