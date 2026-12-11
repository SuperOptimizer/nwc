/* NWC_PERFLINT=1: the performance sanitizer. Every place nwc takes a slower path than its best (a conv's channels padded, a
   GEMM's operand loaded a float at a time, an MX GEMM on its staged form, a direct conv staging a row-major operand, a kernel at
   its default schedule, ...) records a remark on the kernel it lowers: what, the net op it computes, and the fix. The run is
   profiled (as NWC_PROFILE=min), and at exit the remarks print ranked by the time each is estimated to cost: the kernel's time
   times the fraction the remark names, at most its gap to the roofline floor (the gap itself when the remark names none).
   A kernel above 2x its floor with no remark gets one ("unexplained"). mcc's remarks (MCC_PERF_REMARKS, set to a file of the
   run's when unset) join the same report, by kernel name. NWC_PERFLINT_TOP: the remarks listed (default 40). */
#include "jit.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    const jprog *p;   /* while it is not yet linked to a profile entry; null after (or when its program was freed) */
    int k, pid;       /* the kernel; the profile entry's id + 1 (0: never ran) */
    char cat[32], layer[16], conf[12];   /* conf: real (the run's own compile / measurement), standalone (mcc compiling alone) */
    uint64_t opid;    /* the trace node's id (nt_node id) + 1, 0 none */
    int tier;         /* 1 a fallback (nwc's own, mcc's), 3 static advice (mcc's); the measured ones (2) are made by the report */
    double frac;      /* the fraction of the kernel's time it costs; < 0: its gap to the floor */
    int cnt;          /* mcc's: the sites of the category in the kernel (one remark for all) */
    char *op, *msg, *fix, *kn, *loc;
} lrem;
static lrem *rem;
static int nrem, caprem;
static int lon = -1;
static char mccpath[512];

void nwc_perflint_set(int on) { lon = on; }
static int on_env(const char *v)
{
    const char *e = getenv(v);
    return e && *e && strcmp(e, "0");
}
int nwc_perflint(void)
{
    if (lon < 0) {
        lon = on_env("NWC_PERFLINT") || on_env("NWC_REMARKS") || on_env("NWC_EXPLAIN");
        if (lon && !getenv("MCC_PERF_REMARKS")) {   /* (before the compile workers start: they inherit it) */
            const char *td = getenv("TMPDIR") && *getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp";
            snprintf(mccpath, sizeof mccpath, "%s/nwc-perflint-%d.remarks", td, (int)getpid());
            unlink(mccpath);
            setenv("MCC_PERF_REMARKS", mccpath, 1);
        }
    }
    return lon;
}

/* the layer of nwc's own categories */
static const char *cat_layer(const char *cat)
{
    static const struct { const char *pre, *layer; } t[] = {{"conv-staging", "lower"}, {"conv-rowmajor", "lower"}, {"conv-", "conv"}, {"gemm-", "gemm"},
                                                             {"prec-", "prec"}, {"layout-", "lower"}, {"map-", "lower"}, {"fusion-", "lower"},
                                                             {"untuned", "tune"}, {"search-", "search"}};
    for (size_t i = 0; i < sizeof t / sizeof *t; i++)
        if (!strncmp(cat, t[i].pre, strlen(t[i].pre))) return t[i].layer;
    return "nwc";
}

static void add(const char *layer, int tier, const jprog *p, int k, const nt_node *t, const char *cat, double frac, const char *op, const char *fix,
                const char *m)
{
    for (int i = 0; i < nrem; i++) {   /* (once a kernel and category; otherwise once a text) */
        if (k >= 0 && rem[i].p == p && rem[i].k == k && !strcmp(rem[i].cat, cat)) return;
        if (k < 0 && rem[i].k < 0 && !strcmp(rem[i].cat, cat) && !strcmp(rem[i].msg, m) && rem[i].opid == (t ? t->id + 1 : 0)) return;
    }
    if (nrem == caprem) rem = realloc(rem, (size_t)(caprem = caprem ? 2 * caprem : 64) * sizeof *rem);
    lrem *r = &rem[nrem++];
    memset(r, 0, sizeof *r);
    r->p = k < 0 ? nullptr : p, r->k = k, r->frac = frac, r->tier = tier;
    snprintf(r->conf, sizeof r->conf, "real");
    snprintf(r->cat, sizeof r->cat, "%s", cat);
    snprintf(r->layer, sizeof r->layer, "%s", layer);
    char ob[256];
    if (!op && t) op = nwc_lint_op(t, ob, sizeof ob);
    if (!op && p && k >= 0 && k < p->nk) op = p->k[k].lop;
    r->opid = t ? t->id + 1 : p && k >= 0 && k < p->nk ? p->k[k].lid : 0;
    r->op = strdup(op ? op : "");
    r->fix = strdup(fix ? fix : "");
    r->msg = strdup(m);
}

void nwc_lint(const jprog *p, int k, const char *cat, double frac, const char *op, const char *fix, const char *fmt, ...)
{
    if (!nwc_perflint()) return;
    char m[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(m, sizeof m, fmt, ap);
    va_end(ap);
    add(cat_layer(cat), 1, p, k, nullptr, cat, frac, op, fix, m);
}

void nwc_remark(const char *layer, int tier, const jprog *p, int k, const nt_node *t, const char *cat, double frac, const char *fix, const char *fmt, ...)
{
    if (!nwc_perflint()) return;
    char m[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(m, sizeof m, fmt, ap);
    va_end(ap);
    add(layer, tier, p, p ? k : -1, t, cat, frac, nullptr, fix, m);
}

int nwc_lint_count(const char *cat)
{
    int n = 0;
    for (int i = 0; i < nrem; i++) n += !cat || !strcmp(rem[i].cat, cat);
    return n;
}
void nwc_lint_clear(void)
{
    for (int i = 0; i < nrem; i++) free(rem[i].op), free(rem[i].msg), free(rem[i].fix), free(rem[i].kn);
    nrem = 0;
}

/* jit.c's profile: kernel k of p first ran, its entry id (>= 0) and name */
static char **lkop;   /* by profile id: the kernel's net op */
static int nlkop;
void nwc_lint_link(const jprog *p, int k, int id, const char *kn)
{
    if (id >= nlkop) {
        const int n = id + 64;
        lkop = realloc(lkop, (size_t)n * sizeof *lkop);
        memset(lkop + nlkop, 0, (size_t)(n - nlkop) * sizeof *lkop);
        nlkop = n;
    }
    if (p && k >= 0 && k < p->nk && p->k[k].lop && !lkop[id]) lkop[id] = strdup(p->k[k].lop);
    for (int i = 0; i < nrem; i++)
        if (rem[i].p == p && rem[i].k == k) rem[i].p = nullptr, rem[i].pid = id + 1, rem[i].kn = kn ? strdup(kn) : nullptr;
}
/* a program freed: its remarks not linked are of a candidate that never ran (the schedule search's) */
void nwc_lint_forget(const jprog *p)
{
    int j = 0;
    for (int i = 0; i < nrem; i++) {
        if (rem[i].p == p && !rem[i].pid) {
            free(rem[i].op), free(rem[i].msg), free(rem[i].fix), free(rem[i].kn);
            continue;
        }
        rem[j++] = rem[i];
    }
    nrem = j;
}

/* the net op a node computes, for a remark: its kind and shape, and the nearest named parameter it reads (a module's weight:
   where in the net) */
static const nt_node *named(const nt_node *t, int depth)
{
    if (t->op == OP_PARAM && t->name && *t->name) return t;
    if (depth == 0) return nullptr;
    for (int i = 0; i < t->nin; i++) {
        const nt_node *r = named(t->in[i], depth - 1);
        if (r) return r;
    }
    return nullptr;
}
const char *nwc_lint_op(const nt_node *t, char *buf, size_t n)
{
    if (!t) return snprintf(buf, n, "?"), buf;
    char sh[96];
    nwc_shape_str(t, sh, sizeof sh);
    const nt_node *w = named(t, 6);
    if (t->op == OP_CONV || t->op == OP_CONV_BWD_DATA || t->op == OP_CONV_BWD_WEIGHT) {
        const nt_node *W = t->op == OP_CONV_BWD_WEIGHT ? t : t->in[1];
        snprintf(buf, n, "%s %lld->%lld %s%s%s", nwc_op_name[t->op], (long long)W->shape[1], (long long)W->shape[0], sh, w ? " of " : "", w ? w->name : "");
    } else snprintf(buf, n, "%s %s%s%s", nwc_op_name[t->op], sh, w ? " near " : "", w ? w->name : "");
    return buf;
}

/* the report: per profile entry (id) its total time, floor a run and runs, from jit.c's prof_dump */
typedef struct { double t, floor; long n; char what[96]; char kn[40]; } lker;
static lker *lk;
static int nlk;
void nwc_lint_kernel(int id, const char *what, const char *kn, double t, double floor, long n)
{
    if (id >= nlk) {
        lk = realloc(lk, (size_t)(id + 1) * sizeof *lk);
        memset(lk + nlk, 0, (size_t)(id + 1 - nlk) * sizeof *lk);
        nlk = id + 1;
    }
    lker *e = &lk[id];
    e->t = t, e->floor = floor, e->n = n;
    snprintf(e->what, sizeof e->what, "%s", what);
    snprintf(e->kn, sizeof e->kn, "%s", kn ? kn : "");
}

static double lost(const lker *e, double frac)
{
    const double gap = e->t - e->floor * (double)e->n;
    const double l = frac >= 0 ? frac * e->t : gap;
    return l < gap ? (l > 0 ? l : 0) : (gap > 0 ? gap : 0);
}

/* mcc's remarks (kernel TAB category TAB est TAB file:line:col TAB text; fix: hint), to the kernels of that name */
static void read_mcc(void)
{
    const char *path = getenv("MCC_PERF_REMARKS");
    if (!path || path[0] != '/') return;
    FILE *f = fopen(path, "r");
    if (!f) return;
    char line[2048];
    const int n0 = nrem;
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\n")] = 0;
        char *fld[7] = {0};
        int nf = 0;
        for (char *s = line; nf < 7;) {
            fld[nf++] = s;
            char *tab = strchr(s, '\t');
            if (!tab) break;
            *tab = 0, s = tab + 1;
        }
        /* kernel, [tier,] category, est, file:line:col, text; fix: hint */
        int tier = 0;
        if (nf >= 2 && fld[1][0] >= '1' && fld[1][0] <= '3' && !fld[1][1]) {
            tier = fld[1][0] - '0';
            for (int q = 1; q + 1 < nf; q++) fld[q] = fld[q + 1];
            nf--;
        }
        if (nf < 5) continue;
        char kn[64];   /* (a GEMM's pre kernel q.._p, a finisher q.._f: their main kernel's) */
        snprintf(kn, sizeof kn, "%s", fld[0]);
        const size_t kl = strlen(kn);
        if (kl > 2 && kn[kl - 2] == '_') kn[kl - 2] = 0;
        char *fix = strstr(fld[4], "; fix: ");
        if (fix) *fix = 0, fix += 7;
        char cat[40];
        snprintf(cat, sizeof cat, "mcc:%s", fld[1]);
        if (!tier) tier = !strncmp(fld[1], "sass-", 5) || !strncmp(fld[1], "occupancy-", 10) || !strcmp(fld[1], "local-mem") || !strcmp(fld[1], "spill") ? 1 : 3;
        for (int id = 0; id < nlk; id++) {
            if (strcmp(lk[id].kn, kn)) continue;
            int dup = -1;   /* (a category's sites in a kernel, or a kernel compiled more than once: one remark) */
            for (int q = n0; q < nrem && dup < 0; q++)
                if (rem[q].pid == id + 1 && !strcmp(rem[q].cat, cat)) dup = q;
            if (dup >= 0) {
                rem[dup].cnt++;
                continue;
            }
            if (nrem == caprem) rem = realloc(rem, (size_t)(caprem = caprem ? 2 * caprem : 64) * sizeof *rem);
            lrem *r = &rem[nrem++];
            memset(r, 0, sizeof *r);
            snprintf(r->cat, sizeof r->cat, "%s", cat);
            r->pid = id + 1, r->frac = strcmp(fld[2], "-") ? atof(fld[2]) : -1, r->tier = tier;
            snprintf(r->layer, sizeof r->layer, "%s", !strncmp(fld[1], "sass-", 5) ? "sass" : "mcc");
            snprintf(r->conf, sizeof r->conf, "%s", nf >= 6 && fld[5] && !strcmp(fld[5], "standalone") ? "standalone" : "real");
            r->op = strdup(""), r->loc = strdup(strcmp(fld[3], "-") ? fld[3] : ""), r->cnt = 1;
            r->msg = strdup(fld[4]), r->fix = strdup(fix ? fix : ""), r->kn = strdup(kn);
        }
    }
    fclose(f);
}

/* a remark's estimate, ms a run of its kernel: its fraction of the kernel's time, at most the kernel's gap to the floor; of unknown
   cost (frac < 0), a share of the gap among the kernel's remarks of unknown cost in its lowest tier (a fallback explains the gap
   before static advice does: advice of a kernel with a fallback gets none) */
static double est_ms(const lrem *r, const int *nun, const int *tmin)
{
    const int id = r->pid - 1;
    if (id < 0 || id >= nlk || !lk[id].n) return -1;
    const lker *e = &lk[id];
    if (r->frac >= 0) return lost(e, r->frac) * 1e3 / (double)e->n;
    if (r->tier != tmin[id]) return 0;
    return lost(e, -1) * 1e3 / (double)e->n / (nun[id] > 1 ? nun[id] : 1);
}
typedef struct { double ms; int id, cnt; } kgrp;
static int by_kms(const void *a, const void *b)
{
    const double x = ((const kgrp *)a)->ms, y = ((const kgrp *)b)->ms;
    return (x < y) - (x > y);
}

void nwc_lint_report(void)
{
    if (!nwc_perflint() || !nlk) return;
    read_mcc();
    int *nun = calloc((size_t)nlk + 1, sizeof *nun), *tmin = calloc((size_t)nlk + 1, sizeof *tmin), *grp = malloc(((size_t)nlk + 1) * sizeof *grp);
    for (int i = 0; i < nlk; i++) tmin[i] = 9;
    for (int i = 0; i < nrem; i++) {
        const int id = rem[i].pid - 1;
        if (id >= 0 && id < nlk && rem[i].frac < 0 && rem[i].tier < tmin[id]) tmin[id] = rem[i].tier;
    }
    for (int i = 0; i < nrem; i++) {
        const int id = rem[i].pid - 1;
        if (id >= 0 && id < nlk && rem[i].frac < 0 && rem[i].tier == tmin[id]) nun[id]++;
    }
    /* kernels of one name (a net's repeated blocks) one group, ranked by their gap to the floor a run */
    kgrp *g = calloc((size_t)nlk + 1, sizeof *g);
    int ng = 0;
    double tot = 0;
    for (int id = 0; id < nlk; id++) {
        grp[id] = -1;
        if (!lk[id].n) continue;
        int j = 0;
        while (j < ng && !(lk[id].kn[0] && !strcmp(lk[g[j].id].kn, lk[id].kn))) j++;
        if (j == ng) g[ng++] = (kgrp){.id = id};
        const double l = lost(&lk[id], -1) * 1e3 / (double)lk[id].n;
        g[j].ms += l, g[j].cnt++, grp[id] = j, tot += l;
    }
    qsort(g, (size_t)ng, sizeof *g, by_kms);
    for (int j = 0; j < ng; j++)   /* (grp: the sorted index) */
        for (int id = 0; id < nlk; id++)
            if (lk[id].n && lk[id].kn[0] && !strcmp(lk[id].kn, lk[g[j].id].kn)) grp[id] = j;
    const int top = getenv("NWC_PERFLINT_TOP") ? atoi(getenv("NWC_PERFLINT_TOP")) : 40, human = on_env("NWC_PERFLINT") || on_env("NWC_EXPLAIN");
    if (human) {
        fprintf(stderr, "nwc perflint: %.1f ms a step above the kernels' floors, the kernels ranked by it (ms lost a run, the kernel, x its floor, the net op); "
                        "under each its remarks: tier (1 a fallback, 2 measured, 3 advice), category, what, the fix, est. ms\n", tot);
        for (int j = 0; j < ng && j < top; j++) {
            const lker *e = &lk[g[j].id];
            const double x = e->floor > 0 ? e->t / (e->floor * (double)e->n) : 0;
            char kx[16] = "";
            if (g[j].cnt > 1) snprintf(kx, sizeof kx, " x%d", g[j].cnt);
            const char *op = g[j].id < nlkop && lkop[g[j].id] ? lkop[g[j].id] : "";
            fprintf(stderr, "  %8.3f ms  %s%s [%s] x%.1f%s%s\n", g[j].ms, e->what, kx, e->kn, x, op[0] ? "  " : "", op);
            int any = 0;
            for (int t = 1; t <= 3; t++)
                for (int i = 0; i < nrem; i++) {
                    const lrem *r = &rem[i];
                    const int id = r->pid - 1;
                    if (r->tier != t || id != g[j].id) continue;
                    const double m = est_ms(r, nun, tmin);
                    char sites[24] = "";
                    if (r->cnt > 1) snprintf(sites, sizeof sites, " (%d sites)", r->cnt);
                    fprintf(stderr, "      t%d %s%s: %s", r->tier, r->cat, sites, r->msg);
                    if (m > 0) fprintf(stderr, "  [~%.3f ms]", m * g[j].cnt);
                    fprintf(stderr, "\n");
                    if (r->loc && r->loc[0]) fprintf(stderr, "         at %s\n", r->loc);
                    if (r->fix[0]) fprintf(stderr, "         fix: %s\n", r->fix);
                    any = 1;
                }
            if (!any && e->floor > 0 && e->t > 2 * e->floor * (double)e->n) {
                if (e->t / (double)e->n < 20e-6)
                    fprintf(stderr, "      t2 launch-bound: %.1f us a run, too little work to fill the GPU\n         fix: fused with its neighbours, or more work a launch (a larger batch or patch)\n",
                            e->t / (double)e->n * 1e6);
                else fprintf(stderr, "      t2 unexplained: %.1fx its floor, no remark names a cause\n         fix: profile it (NWC_KEEP_SOURCE=1, ncu); a remark where nwc takes the path\n", x);
            }
        }
        for (int i = 0; i < nrem; i++)   /* the program's remarks: no kernel's time to rank them by */
            if (rem[i].k < 0 && !rem[i].pid) fprintf(stderr, "  (a step) t%d %s: %s\n         fix: %s\n", rem[i].tier, rem[i].cat, rem[i].msg, rem[i].fix);
    }
    const char *mo = getenv("NWC_REMARKS");
    FILE *mf = !mo || !*mo || !strcmp(mo, "0") ? nullptr : !strcmp(mo, "1") || !strcmp(mo, "-") ? stderr : fopen(mo, "a");
    if (mf) {   /* nwc-remark v1: one line a remark (docs/internals.md#remarks) */
        for (int i = 0; i < nrem; i++) {
            const lrem *r = &rem[i];
            const int id = r->pid - 1;
            const lker *e = id >= 0 && id < nlk && lk[id].n ? &lk[id] : nullptr;
            char est[32] = "-", op[24] = "-";
            const double m = est_ms(r, nun, tmin);
            if (m >= 0) snprintf(est, sizeof est, "%.4f", m);
            if (r->opid) snprintf(op, sizeof op, "n%llu", (unsigned long long)(r->opid - 1));
            const char *prov = r->loc && r->loc[0] ? r->loc : r->op[0] ? r->op : e && id < nlkop && lkop[id] ? lkop[id] : "-";
            char msg[1100];
            snprintf(msg, sizeof msg, r->cnt > 1 ? "%s (%d sites)" : "%s", r->msg, r->cnt);
            fprintf(mf, "nwc-remark v1\t%s\t%d\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", r->layer[0] ? r->layer : "nwc", r->tier, e && e->kn[0] ? e->kn : r->kn ? r->kn : "-", op,
                    prov, est, r->conf, r->cat, msg, r->fix[0] ? r->fix : "-");
        }
        for (int id = 0; id < nlk; id++) {
            int has = 0;
            for (int i = 0; i < nrem && !has; i++) has = rem[i].pid == id + 1;
            if (!has && lk[id].n && lk[id].floor > 0 && lk[id].t > 2 * lk[id].floor * (double)lk[id].n)
                fprintf(mf, "nwc-remark v1\tprof\t2\t%s\t-\t%s\t%.4f\treal\t%s\t%.1fx its floor (%.3f ms a run)\t-\n", lk[id].kn[0] ? lk[id].kn : "-",
                        id < nlkop && lkop[id] ? lkop[id] : lk[id].what, lost(&lk[id], -1) * 1e3 / (double)lk[id].n,
                        lk[id].t / (double)lk[id].n < 20e-6 ? "launch-bound" : "unexplained", lk[id].t / (lk[id].floor * (double)lk[id].n), lk[id].t * 1e3 / (double)lk[id].n);
        }
        if (mf != stderr) fclose(mf);
    }
    free(g), free(nun), free(tmin), free(grp);
}
