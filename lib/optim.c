/* Optimisers and EMA, written as nt_* graphs so the update is compiled with the step. Values that change from step to
   step (the bias corrections) are inputs, not constants, so every step has the same graph. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/nwc.h"

static nt scalar(double v)
{
    const float f = (float)v;
    return nt_input(NT_F32, 0, nullptr, &f);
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
    o->lr = 1e-3, o->beta1 = 0.9, o->beta2 = 0.999, o->eps = 1e-8;
    o->p = calloc((size_t)n, sizeof *o->p), o->m = calloc((size_t)n, sizeof *o->m), o->v = calloc((size_t)n, sizeof *o->v);
    if (!o->p || !o->m || !o->v) nwc_fail("out of memory");
    for (int i = 0; i < n; i++) {
        o->p[i] = params[i];
        o->m[i] = like("m", params[i]);
        if (kind == NT_ADAMW) o->v[i] = like("v", params[i]);
    }
}

void nt_opt_step(nt_opt *o, const nt *g)
{
    o->t++;
    nt lr = scalar(o->lr);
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
    nt c1 = scalar(1.0 / (1.0 - pow(b1, (double)o->t))), c2 = scalar(1.0 / (1.0 - pow(b2, (double)o->t)));
    for (int i = 0; i < o->n; i++) {
        nt m = nt_add(nt_muls(o->m[i], b1), nt_muls(g[i], 1 - b1));
        nt v = nt_add(nt_muls(o->v[i], b2), nt_muls(nt_square(g[i]), 1 - b2));
        nt_assign(o->m[i], m), nt_assign(o->v[i], v);
        nt u = nt_div(nt_mul(m, c1), nt_adds(nt_sqrt(nt_mul(v, c2)), o->eps));
        if (o->wd != 0) u = nt_add(u, nt_muls(o->p[i], o->wd));
        nt_assign(o->p[i], nt_sub(o->p[i], nt_mul(lr, u)));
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
