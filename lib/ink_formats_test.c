/* The ink nets as `inksdk run` takes them: each whole, random weights, in its own default number formats, one window through ink_infer. A format list (lib/ink.c) asks for its places by name, and nwc's
   graph gives the names: a change of a net's graph can leave a line without any place. Then the program stops (Studio from 6dd060a on, whose group norms made the places "act:conv:" go) or, where
   the line is optional ('?', Reader V5's), goes on in other formats and says nothing. Here every line must still find a place */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "jit.h"
#include "ink_int.h"
#include "nt_ink.h"

/* the lines of the set that name no place of the dump (NWC_PREC_SITES) */
static int lost(const char *set, const char *dump)
{
    FILE *f = fopen(dump, "r");
    if (!f) return printf("  no dump of the places\n"), 1;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    char *d = calloc((size_t)n + 1, 1);
    rewind(f);
    const size_t got = fread(d, 1, (size_t)n, f);
    fclose(f), d[got] = 0;
    int bad = 0, lines = 0;
    for (const char *s = set + (*set == '='); *s;) {
        char pat[200] = "";
        s += strspn(s, " ;?");
        if (sscanf(s, "~%199[^ ;]", pat) == 1 && strcmp(pat, "act:conv:")) {   /* (that one: for INK_GN=0 alone) */
            int hit = 0;
            lines++;
            for (const char *k = d; !hit && (k = strstr(k, "key=")); k++) {
                const char *e = k + strcspn(k, " \n"), *h = strstr(k, pat);
                hit = h && h < e;
            }
            if (!hit) bad = 1, printf("  FAIL: \"~%s\" names no place\n", pat);
        }
        s += strcspn(s, ";");
    }
    if (!lines) bad = 1, printf("  FAIL: no line read\n");
    return free(d), bad;
}
static int one(const char *id)
{
    if (nwc_backend() != BK_GPU) return printf("  no GPU\n"), NWC_SKIP;   /* (the processor computes in f32 whatever the formats) */
    const ink_profile *p = ink_profile_find(id);
    const int64_t D = p->depth, T = p->tile, n = T * T;
    const char *td = getenv("TMPDIR");
    char dump[1200];
    snprintf(dump, sizeof dump, "%s/ink-places-%d", td && *td ? td : "/tmp", (int)p->fam);
    remove(dump);
    unsetenv("NWC_PREC_SET"), unsetenv("INK_GN"), setenv("NWC_PREC", "auto", 1);   /* (as a user runs it: the tests are in f32, where no list is read) */
    ink_model *m = ink_model_open(p, nullptr, 1);
    if (!m) return printf("  FAIL: no model\n"), 1;
    ink_model_synth(m);
    const char *fm = ink_formats(m, m->p->fam == INK_STUDIO ? "auto" : nullptr);   /* (as examples/inksdk.c asks without --prec) */
    uint8_t *v = malloc((size_t)(D * n)), *ok = calloc((size_t)n, 1);
    float *y = calloc((size_t)n, sizeof(float));
    for (int64_t i = 0; i < D * n; i++) v[i] = (uint8_t)(60 + 120 * ink_synth("x", i));
    setenv("NWC_PREC_SITES", dump, 1);
    const int64_t run = ink_infer(m, v, D, T, T, INK_FORWARD, y, nullptr, ok);
    unsetenv("NWC_PREC_SITES");
    double lo = 1e9, hi = -1e9;
    int64_t odd = 0;
    for (int64_t i = 0; i < n; i++) {
        odd += !isfinite(y[i]);
        if (ok[i]) lo = fmin(lo, y[i]), hi = fmax(hi, y[i]);
    }
    int bad = run < 1 || odd || !(hi >= lo) || lo < 0 || hi > 1;
    printf("  %-26s %s: %lld windows, map %.4f to %.4f, %lld not numbers%s\n", id, fm ? fm : "-", (long long)run, lo, hi, (long long)odd, bad ? "  FAIL" : "");
    if (m->prec && *m->prec) bad |= lost(m->prec, dump);
    remove(dump);
    ink_model_free(m);
    return free(v), free(ok), free(y), bad;
}
/* (a test a net: a process's first graph alone must find every place that its list names) */
static int test_ink_formats_v3(void) { return one("ink_9um@reader-v3"); }
static int test_ink_formats_v4(void) { return one("ink_9um@reader-v4"); }
static int test_ink_formats_studio(void) { return one("studio@softloss-20261023"); }
static int test_ink_formats_v5(void) { return one("reader5@v5"); }
static int test_ink_formats_ink2d(void) { return one("ink2d@small-2.8m"); }
NWC_TEST_F(ink_formats_v3, NWC_T_PLAIN);
NWC_TEST_F(ink_formats_v4, NWC_T_PLAIN);
NWC_TEST_F(ink_formats_studio, NWC_T_PLAIN);
NWC_TEST_F(ink_formats_v5, NWC_T_PLAIN);
NWC_TEST_F(ink_formats_ink2d, NWC_T_PLAIN);
