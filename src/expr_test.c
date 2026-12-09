/* Simplification of the scalar expression pool (expr.c): div / mod identities, substitution, integer bounds. */
#include <stdio.h>
#include "nwc.h"
#include "jit.h"

static int check(const char *what, int got, int want)
{
    if (got != want) printf("  %s: node %d, want %d\n", what, got, want);
    return got != want;
}

static int test_expr_mod_div(void)
{
    int bad = 0;
    xpool p = {0};
    p.vext[0] = 1000;
    const int x = x_var(&p, 0), a = x_ci(&p, 7), b = x_ci(&p, 5);
    /* (a) x % a + (x / a) * a == x */
    int s = x_bin(&p, B_ADD, x_bin(&p, B_MOD, x, a), x_bin(&p, B_MUL, x_bin(&p, B_DIV, x, a), a));
    bad |= check("x%a + (x/a)*a", s, x);
    /* (b) x % a + ((x / a) % b) * a == x % (a * b) */
    const int lhs = x_bin(&p, B_ADD, x_bin(&p, B_MOD, x, a),
                          x_bin(&p, B_MUL, x_bin(&p, B_MOD, x_bin(&p, B_DIV, x, a), b), a));
    bad |= check("x%a + ((x/a)%b)*a", lhs, x_bin(&p, B_MOD, x, x_ci(&p, 35)));
    x_free(&p);

    /* (c) h in [0,9], k in [0,31]: (32h + k) / 64 == h / 2 and (32h + k) % 64 == 32 (h % 2) + k */
    p = (xpool){0};
    p.vext[0] = 10, p.vext[1] = 32;
    const int h = x_var(&p, 0), k = x_var(&p, 1);
    const int n = x_bin(&p, B_ADD, x_bin(&p, B_MUL, x_ci(&p, 32), h), k);
    bad |= check("(32h+k)/64 == h/2", x_bin(&p, B_DIV, n, x_ci(&p, 64)), x_bin(&p, B_DIV, h, x_ci(&p, 2)));
    const int r = x_bin(&p, B_ADD, x_bin(&p, B_MUL, x_ci(&p, 32), x_bin(&p, B_MOD, h, x_ci(&p, 2))), k);
    bad |= check("(32h+k)%64 == 32(h%2)+k", x_bin(&p, B_MOD, n, x_ci(&p, 64)), r);
    x_free(&p);
    return bad;
}

static int test_expr_subst(void)
{
    int bad = 0;
    xpool p = {0};
    p.vext[0] = 10, p.vext[1] = 10;
    const int i = x_var(&p, 0), j = x_var(&p, 1);
    const int e = x_bin(&p, B_ADD, x_bin(&p, B_MUL, x_ci(&p, 3), i), j);
    bad |= check("subst i->4", x_subst(&p, e, 0, x_ci(&p, 4)), x_bin(&p, B_ADD, x_ci(&p, 12), j));
    bad |= check("subst j->2", x_subst(&p, e, 1, x_ci(&p, 2)), x_bin(&p, B_ADD, x_bin(&p, B_MUL, x_ci(&p, 3), i), x_ci(&p, 2)));
    x_free(&p);
    return bad;
}

static int test_expr_bounds(void)
{
    int bad = 0;
    xpool p = {0};
    p.vext[0] = 10, p.vext[1] = 32;
    const int h = x_var(&p, 0), k = x_var(&p, 1);
    const int e1 = x_bin(&p, B_ADD, x_bin(&p, B_MUL, x_ci(&p, 32), h), k);   /* [0, 319] */
    const int e2 = x_bin(&p, B_MOD, h, x_ci(&p, 4));                          /* [0, 3] */
    const int e3 = x_bin(&p, B_DIV, e1, x_ci(&p, 64));                        /* [0, 4] */
    struct { int id; int64_t lo, hi; } want[] = {{h, 0, 9}, {k, 0, 31}, {e1, 0, 319}, {e2, 0, 3}, {e3, 0, 4}};
    for (unsigned w = 0; w < sizeof want / sizeof want[0]; w++) {
        const xn *x = &p.x[want[w].id];
        if (x->lo != want[w].lo || x->hi != want[w].hi) {
            printf("  bounds[%u]: [%lld, %lld], want [%lld, %lld]\n", w, (long long)x->lo, (long long)x->hi,
                   (long long)want[w].lo, (long long)want[w].hi);
            bad = 1;
        }
    }
    x_free(&p);
    return bad;
}

NWC_TEST_F(expr_mod_div, NWC_T_QUICK);
NWC_TEST_F(expr_subst, NWC_T_QUICK);
NWC_TEST_F(expr_bounds, NWC_T_QUICK);
