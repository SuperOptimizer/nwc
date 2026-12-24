/* nt_export_c: a net as one C file that any C11 compiler builds and that needs nothing of nwc, mcc or CUDA's toolkit to run: the
   run time (frozen/one.c, embedded: freeze_files.c), the CPU kernels as C (emit.c's, made portable here), the GPU kernels as the
   machine code our own assembler makes (mcuda's sass/), or as PTX, and the plan of launches jit.c works out (plan_gpu). The steps are
   recorded as freezing records them (freeze.c). */
#include <dirent.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include <mcuda.h>
#include "freeze.h"

extern const char nwc_one_c[];
int nwc_c_split(const kern *k);
int64_t nwc_c_gemm_tasks(const kern *k);
int nwc_c_gemm_ks(const kern *k);
/* mcuda's assembler (microc sass/px_elf.h, sass/sass.h; cuda/mux/mkmux.sh puts mgpu_ before the GPU run time's names): PTX texts to a cubin for the set compute capability */
extern int mgpu_px_cubin(const char *const *text, int ntext, unsigned char **out, size_t *olen, FILE *log, char *why) __attribute__((weak));
extern int mgpu_sass_set_sm(int sm) __attribute__((weak));
extern int mgpu_px_elf_abi7 __attribute__((weak));

typedef struct { char *s; size_t n, cap; } sb;
static void put(sb *b, const char *s, size_t n)
{
    if (b->n + n + 1 > b->cap) {
        b->s = realloc(b->s, b->cap = 2 * b->cap + n + 4096);
        if (!b->s) nwc_fail("out of memory");
    }
    memcpy(b->s + b->n, s, n), b->n += n, b->s[b->n] = 0;
}
static void sp(sb *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void sp(sb *b, const char *fmt, ...)
{
    char t[4096];
    va_list ap;
    va_start(ap, fmt);
    const int w = vsnprintf(t, sizeof t, fmt, ap);
    va_end(ap);
    if (w < 0 || (size_t)w >= sizeof t) nwc_fail("export: a line of %d characters", w);
    put(b, t, (size_t)w);
}
static int refuse(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static int refuse(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "nwc: export: ");
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    return -1;
}
static void cstr(sb *b, const char *s)
{
    sp(b, "\"");
    for (; *s; s++) {
        const unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\' || c < 32 || c > 126 || c == '?') sp(b, "\\%03o", c);
        else put(b, s, 1);
    }
    sp(b, "\"");
}
/* text of the caller's in the head comment: what would end the comment taken out */
static void comment(sb *b, const char *label, const char *s)
{
    sp(b, "   %s", label);
    for (; *s; s++) {
        if (*s == '\n') sp(b, "\n   ");
        else if ((*s == '*' && s[1] == '/') || (*s == '/' && s[1] == '*')) put(b, s, 1), put(b, " ", 1);
        else put(b, s, 1);
    }
    sp(b, "\n");
}
/* bytes as x_decode reads them: strings of 13,000 characters (MSVC takes 16,380 in one), a null after the last */
static void data(sb *b, const char *name, const unsigned char *d, size_t n)
{
    char ln[13000 + 8];
    sp(b, "static const char *const %s[] = {\n", name);
    for (size_t i = 0; i < n;) {
        size_t w = 0;
        ln[w++] = '"';
        for (; i < n && w < 13001; i += 4) {
            uint32_t v = 0;
            for (size_t j = 0; j < 4 && i + j < n; j++) v |= (uint32_t)d[i + j] << 8 * j;
            for (int j = 4; j >= 0; j--) {
                const char c = (char)(40 + v % 85);
                ln[w + (size_t)j] = c == '?' ? '}' : c == '\\' ? '~' : c;
                v /= 85;
            }
            w += 5;
        }
        memcpy(ln + w, "\",\n", 3);
        put(b, ln, w + 3);
    }
    sp(b, "0};\n");
}
static size_t esize(int dt) { return dt == NT_U8 ? 1 : dt == ST_BF16 ? 2 : 4; }
static int64_t prod(const int64_t *v, int n)
{
    int64_t r = 1;
    for (int i = 0; i < n; i++) r *= v[i];
    return r;
}
/* a type of the interface, or -1 */
static int xtype(int dt) { return dt == NT_F32 ? 0 : dt == NT_I32 ? 1 : dt == NT_U8 ? 2 : -1; }
static const char *tname(int t) { return t == 0 ? "float32" : t == 1 ? "int32" : "uint8"; }

/* the file goes to others: nothing in it may name this machine's user, folders or host. 0, or the word found */
static const char *leak(const char *d, size_t n)
{
    static char w[6][1100];
    const char *const e[4] = {getenv("HOME"), getenv("USERPROFILE"), getenv("USERNAME"), getenv("USER")};
    for (int i = 0; i < 4; i++) snprintf(w[i], sizeof w[i], "%s", e[i] ? e[i] : "");
    if (!getcwd(w[4], sizeof w[4])) w[4][0] = 0;
    if (gethostname(w[5], sizeof w[5] - 1)) w[5][0] = 0;
    for (int i = 0; i < 6; i++) {
        const size_t l = strlen(w[i]);
        if (l < 4 || !strcmp(w[i], "root") || !strcmp(w[i], "/root") || !strcmp(w[i], "localhost")) continue;
        if (memmem(d, n, w[i], l)) return w[i];
    }
    return nullptr;
}

/* ---- the interface: what every program recorded takes and gives ---- */
typedef struct { const char *name; int dt; fshape sh; int64_t numel; const void *fixed; uint64_t off; int named; } port;
typedef struct { port in[64], out[64], fix[64]; int nin, nout, nfix; uint64_t fixbytes; } iface;
static int is_fixed(const nt_export_opts *o, const char *name)
{
    for (int i = 0; o->fixed && o->fixed[i]; i++)
        if (!strcmp(o->fixed[i], name)) return 1;
    return 0;
}
static int add_port(port *v, int *n, port q, const char *what)
{
    for (int i = 0; i < *n; i++)
        if (!strcmp(v[i].name, q.name)) return refuse("two %ss named '%s' (nt_name)", what, q.name);
    if (*n == 64) return refuse("more than 64 %ss", what);
    if (q.sh.rank > 8) return refuse("%s '%s' has %d axes", what, q.name, q.sh.rank);
    v[(*n)++] = q;
    return 0;
}
static int gather(const fprog *f, const nt_export_opts *o, iface *I)
{
    const jprog *p = f->p;
    for (int s = 0; s < p->nslot; s++) {
        const jslot *q = &p->slot[s];
        if (q->kind != SB_INPUT) continue;
        port t = {.name = f->sname[s], .dt = (int)q->dt, .sh = f->sshape[s], .numel = q->numel};
        if (xtype(t.dt) < 0) return refuse("input '%s' is of a type the file cannot take", t.name);
        t.named = f->named[s];
        if (!t.named || is_fixed(o, t.name)) {
            if (!(t.fixed = f->indata[s])) return refuse("input '%s' is too large to be fixed in the file%s", t.name, t.named ? "" : " (it has no name: nt_name)");
            t.off = I->fixbytes, I->fixbytes += (nwc_slot_bytes(q) + 255) / 256 * 256;
            if (add_port(I->fix, &I->nfix, t, "fixed input")) return -1;
        } else if (add_port(I->in, &I->nin, t, "input")) return -1;
    }
    for (int r = 0; r < p->nroot; r++) {
        const jroot *q = &p->root[r];
        const jslot *z = &p->slot[q->slot];
        if (q->kind == 1) return refuse("the step assigns to '%s': only inference is exported, not training", f->rname[r]);
        port t = {.name = f->rname[r], .dt = (int)z->dt, .sh = f->rshape[r], .numel = z->numel};
        if (xtype(t.dt) < 0) return refuse("output '%s' is of a type the file cannot give", t.name);
        if (add_port(I->out, &I->nout, t, "output")) return -1;
    }
    return I->nout ? 0 : refuse("the step has no output (nt_out)");
}
static int find(const port *v, int n, const char *name)
{
    for (int i = 0; i < n; i++)
        if (!strcmp(v[i].name, name)) return i;
    return -1;
}
/* the two programs (GPU, CPU) of one net: the same inputs, outputs and parameters, by name, shape and type */
static int same_ports(const port *a, int na, const port *b, int nb, const char *what)
{
    if (na != nb) return refuse("the GPU's and the CPU's programs differ: %d and %d %ss", na, nb, what);
    for (int i = 0; i < na; i++) {
        const int j = find(b, nb, a[i].name);
        if (j < 0) return refuse("the GPU's and the CPU's programs differ: %s '%s' is in one only", what, a[i].name);
        if (a[i].dt != b[j].dt || a[i].sh.rank != b[j].sh.rank || memcmp(a[i].sh.shape, b[j].sh.shape, (size_t)a[i].sh.rank * sizeof(int64_t)))
            return refuse("the GPU's and the CPU's programs differ in the shape or type of %s '%s'", what, a[i].name);
        if (a[i].fixed && memcmp(a[i].fixed, b[j].fixed, (size_t)a[i].numel * esize(a[i].dt)))
            return refuse("fixed input '%s' changed between the GPU's run and the CPU's", a[i].name);
    }
    return 0;
}
static int same_params(const fprog *a, const fprog *b, int npar)
{
    int *u = calloc((size_t)npar + 1, sizeof *u), bad = -1;
    for (int s = 0; s < a->p->nslot; s++)
        if (a->p->slot[s].kind == SB_PARAM) u[a->sparam[s]] |= 1;
    for (int s = 0; s < b->p->nslot; s++)
        if (b->p->slot[s].kind == SB_PARAM) u[b->sparam[s]] |= 2;
    for (int i = 0; i < npar; i++)
        if (u[i] != 3) bad = i;
    free(u);
    return bad;
}

/* ---- the CPU's kernels: emit.c's text, what only mcc or GCC has taken out of it ---- */
static char *cut(char *s, const char *from, const char *to, const char *with)   /* [from, to) replaced; null (and s freed) if not there */
{
    char *a = strstr(s, from), *e = a ? strstr(a, to) : nullptr;
    if (!e) return free(s), nullptr;
    sb b = {0};
    put(&b, s, (size_t)(a - s)), put(&b, with, strlen(with)), put(&b, e, strlen(e));
    free(s);
    return b.s;
}
static char *subst(char *s, const char *from, const char *to)
{
    sb b = {0};
    const char *p = s, *q;
    while ((q = strstr(p, from))) put(&b, p, (size_t)(q - p)), put(&b, to, strlen(to)), p = q + strlen(from);
    put(&b, p, strlen(p));
    free(s);
    return b.s;
}
static char *cpu_source(const jprog *p, uint64_t *turnbytes)
{
    static const char ukr[] = "extern int sched_yield(void);\n";
    char *s = nwc_emit_c(p);
    s = cut(s, "struct nwc_libm {", "#define F static inline", "");   /* (the C library's functions by a table: here they are linked) */
    if (s) s = cut(s, "#include <immintrin.h>\n#include <stdlib.h>\n", "static inline void nwc_ukr(", "#ifdef X_AVX2\n");
    if (s) s = cut(s, ukr, "static inline void nwc_turn(",
                   "#else\n"
                   "static inline void nwc_ukr(int64_t kc, const float *a, const float *b, float *c, int ldc) {\n"
                   "    float t[5][16];\n"
                   "    for (int i = 0; i < 5; i++) for (int j = 0; j < 16; j++) t[i][j] = c[i * ldc + j];\n"
                   "    for (int64_t k = 0; k < kc; k++, b += 16, a += 5)\n"
                   "        for (int i = 0; i < 5; i++) for (int j = 0; j < 16; j++) t[i][j] += a[i] * b[j];\n"
                   "    for (int i = 0; i < 5; i++) for (int j = 0; j < 16; j++) c[i * ldc + j] = t[i][j];\n"
                   "}\n"
                   "#endif\n");
    char *const tab = s ? strstr(s, "void (*const nwc_kernels[])") : nullptr;   /* (the last of the text) */
    if (!tab) return free(s), refuse("the CPU kernels' text is not as src/export.c knows it (src/emit.c changed)"), nullptr;
    *tab = 0;
    s = subst(s, "sched_yield()", "x_yield()");
    s = subst(s, "__atomic_load_n(t, __ATOMIC_ACQUIRE)", "X_LOAD32(t)");
    s = subst(s, "__atomic_store_n(", "X_STORE32(");
    s = subst(s, ", __ATOMIC_RELEASE)", ")");
    /* a split sum's turns: static arrays, which two copies of a net would share; in each net's own memory instead */
    uint64_t at = 0;
    sb b = {0};
    const char *q = s, *t;
    while ((t = strstr(q, "static int turn"))) {
        int k = 0;
        long long n = 0;
        if (sscanf(t, "static int turn%d[%lld];", &k, &n) != 2) break;
        put(&b, q, (size_t)(t - q));
        sp(&b, "#define turn%d ((int *)B[-1] + %llu)", k, (unsigned long long)at);
        at += (uint64_t)n, q = strchr(t, ';') + 1;
    }
    put(&b, q, strlen(q));
    free(s);
    *turnbytes = at * sizeof(int);
    static const char *const no[] = {"__atomic", "__builtin", "__attribute__", "nullptr", "typeof", "constexpr"};
    for (size_t i = 0; i < sizeof no / sizeof *no; i++)
        if (strstr(b.s, no[i])) return refuse("a CPU kernel uses %s, which not every compiler has", no[i]), free(b.s), nullptr;
    return b.s;
}
static int emit_cpu(sb *k, sb *t, const fprog *f, const iface *I, uint64_t *arena)
{
    const jprog *p = f->p;
    uint64_t turn = 0;
    char *src = cpu_source(p, &turn);
    if (!src) return -1;
    sp(k, "/* ---- the CPU's kernels ---- */\n#ifndef NWCX_NO_CPU\n"
          "#if defined(__clang__)\n#ifdef X_AVX2\n#pragma clang attribute push(__attribute__((target(\"avx2,fma\"))), apply_to = function)\n#endif\n"
          "#pragma clang fp reassociate(on) contract(fast)\n#pragma clang diagnostic push\n#pragma clang diagnostic ignored \"-Wunused-variable\"\n#pragma clang diagnostic ignored \"-Wunused-function\"\n"
          "#elif defined(__GNUC__) && !defined(__mcc__)\n#pragma GCC push_options\n#pragma GCC diagnostic push\n#pragma GCC diagnostic ignored \"-Wunused-variable\"\n#pragma GCC diagnostic ignored \"-Wunused-function\"\n#ifdef X_AVX2\n#pragma GCC target(\"avx2,fma\")\n#endif\n#pragma GCC optimize(\"O3\", \"fast-math\")\n"
          "#elif defined(_MSC_VER)\n#pragma float_control(precise, off, push)\n#pragma fp_contract(on)\n#endif\n");
    put(k, src, strlen(src));
    free(src);
    sp(k, "#undef F\n#undef FI\n#undef fabsf\n"
          "#if defined(__clang__)\n#ifdef X_AVX2\n#pragma clang attribute pop\n#endif\n#pragma clang fp reassociate(off) contract(on)\n#pragma clang diagnostic pop\n"
          "#elif defined(__GNUC__) && !defined(__mcc__)\n#pragma GCC pop_options\n#pragma GCC diagnostic pop\n#elif defined(_MSC_VER)\n#pragma float_control(pop)\n#endif\n#endif\n");
    sp(t, "#ifndef NWCX_NO_CPU\nstatic const x_slot x_cslot[] = {\n");
    for (int s = 0; s < p->nslot; s++) {
        const jslot *q = &p->slot[s];
        const int fx = q->kind == SB_INPUT ? find(I->fix, I->nfix, f->sname[s]) : -1;
        if (q->kind == SB_TEMP) sp(t, "{X_TEMP, 0, %zu},\n", q->off);
        else if (q->kind == SB_PARAM) sp(t, "{X_PARAM, %d, 0},\n", f->sparam[s]);
        else if (fx >= 0) sp(t, "{X_FIXED, %d, 0},\n", fx);
        else sp(t, "{X_INPUT, %d, 0},\n", find(I->in, I->nin, f->sname[s]));
    }
    sp(t, "{0, 0, 0}};\nstatic const x_ck x_cker[] = {\n");
    for (int i = 0; i < p->nk; i++) {   /* (as jit.c nwc_cpu_kernel) */
        const kern *q = &p->k[i];
        int zero = -1, serial = 0;
        int64_t n;
        if (q->kind == K_SCATTER) zero = q->out, serial = 1;
        if (q->kind == K_MX4) n = p->slot[q->out].numel / 32;
        else if (q->kind == K_QST) n = prod(q->shape, q->rank);
        else if (q->kind == K_GEMM) {
            n = nwc_c_gemm_tasks(q);
            if (nwc_c_gemm_ks(q) > 1) zero = q->out;
        } else n = prod(q->shape, nwc_c_split(q));
        sp(t, "{k%d, %lld, %d, %d, %zu},\n", i, (long long)n, serial, zero, zero >= 0 ? (size_t)p->slot[zero].numel * esize((int)p->slot[zero].dt) : (size_t)0);
    }
    sp(t, "{0, 0, 0, 0, 0}};\nstatic const int x_cout[] = {");
    for (int j = 0; j < I->nout; j++)
        for (int r = 0; r < p->nroot; r++)
            if (!strcmp(f->rname[r], I->out[j].name)) sp(t, "%d, ", p->root[r].slot);
    sp(t, "0};\n#define X_CPU x_cslot, %d, x_cker, %d, x_cout, %lluull, %lluull\n#else\n#define X_CPU 0, 0, 0, 0, 0, 0, 0\n#endif\n", p->nslot, p->nk,
       (unsigned long long)p->arena_bytes, (unsigned long long)turn);
    *arena = p->arena_bytes;
    return 0;
}

/* ---- the GPU's ---- */
typedef struct { const char *name; void *mod; char *ptx; unsigned char *code; size_t ncode; } gfn;
typedef struct { gfn *v; int n; } gfns;
static int fn_index(gfns *F, const char *name, void *mod)
{
    for (int i = 0; i < F->n; i++)
        if (!strcmp(F->v[i].name, name)) return i;
    F->v = realloc(F->v, (size_t)(F->n + 1) * sizeof *F->v);
    F->v[F->n] = (gfn){.name = name, .mod = mod};
    return F->n++;
}
static char *slurp(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = malloc((size_t)n + 1);
    if (!s || fread(s, 1, (size_t)n, f) != (size_t)n) return fclose(f), free(s), nullptr;
    fclose(f);
    s[n] = 0;
    return s;
}
/* the comments of a PTX text (they may name files) taken out */
static void ptx_strip(char *s)
{
    char *o = s;
    for (char *l = s; *l;) {
        char *e = strchr(l, '\n');
        const size_t n = e ? (size_t)(e + 1 - l) : strlen(l);
        if (strncmp(l, "//", 2)) memmove(o, l, n), o += n;
        l += n;
    }
    *o = 0;
}
/* each kernel's own PTX, whole (its unit's text cut to it, the device library's functions it calls in it), as mcuda gives it to the
   assembler: MCUDA_DUMP */
static int kernel_texts(gfns *F)
{
    char dir[1024];
    const char *tmp = getenv("TMPDIR");
    snprintf(dir, sizeof dir, "%s/nwc_export_XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) return refuse("no temporary directory (%s)", dir);
    char *was = getenv("MCUDA_DUMP") ? strdup(getenv("MCUDA_DUMP")) : nullptr;
    int bad = 0;
    setenv("MCUDA_DUMP", dir, 1);
    for (int i = 0; i < F->n; i++) {
        int seen = 0;
        for (int j = 0; j < i; j++) seen |= F->v[j].mod == F->v[i].mod;
        if (!seen) __mcuda_precompile(F->v[i].mod, 0, 1);
    }
    if (was) setenv("MCUDA_DUMP", was, 1);
    else unsetenv("MCUDA_DUMP");
    free(was);
    for (int i = 0; i < F->n; i++) {
        char p0[1400], p1[1400];
        snprintf(p0, sizeof p0, "%s/%s.0.ptx", dir, F->v[i].name), snprintf(p1, sizeof p1, "%s/%s.1.ptx", dir, F->v[i].name);
        F->v[i].ptx = slurp(p0);
        if (!F->v[i].ptx && !bad++) refuse("no PTX of kernel %s (is a GPU there?)", F->v[i].name);
        else if (!access(p1, R_OK) && !bad++) refuse("kernel %s is of several texts", F->v[i].name);
        if (F->v[i].ptx) ptx_strip(F->v[i].ptx);
    }
    /* (the units have kernels this program does not launch: every file there is ours) */
    DIR *d = opendir(dir);
    for (struct dirent *e; d && (e = readdir(d));) {
        char q[1400];
        snprintf(q, sizeof q, "%s/%s", dir, e->d_name);
        if (strcmp(e->d_name, ".") && strcmp(e->d_name, "..")) unlink(q);
    }
    if (d) closedir(d);
    rmdir(dir);
    return bad ? -1 : 0;
}
/* a generation of GPUs in the file: its program (a net is lowered anew for each: what the kernels may use differs), its kernels'
   machine code (code: 0 when our assembler has none for it), their PTX */
enum { GENS = 8 };
typedef struct { int at, sm, ran, code, ptx, nptx, nkern; uint64_t arena; const fprog *f; } gen;
static int emit_gpu(sb *t, gen *G, int gi, const iface *I, const nt_export_opts *o)
{
    const fprog *f = G->f;
    jprog *p = (jprog *)f->p;
    const int sm = G->sm;
    gfns F = {0};
    sb args = {0}, vals = {0};
    int na = 0, nv = 0, nl = 0, rc = -1;
    nwc_gpu_plan(p);
    sp(t, "/* the program of GPUs of compute capability %d.%d: buffers, launches */\nstatic const x_slot x_g%dslot[] = {\n", sm / 10, sm % 10, gi);
    for (int s = 0; s < p->nslot; s++) {
        const jslot *q = &p->slot[s];
        const int fx = q->kind == SB_INPUT ? find(I->fix, I->nfix, f->sname[s]) : -1;
        if (q->kind == SB_TEMP) sp(t, "{X_TEMP, 0, %zu},\n", q->off);
        else if (q->kind == SB_PARAM) sp(t, "{X_PARAM, %d, 0},\n", f->sparam[s]);
        else if (fx >= 0) sp(t, "{X_FIXED, %d, 0},\n", fx);
        else sp(t, "{X_INPUT, %d, %zu},\n", find(I->in, I->nin, f->sname[s]), q->off);
    }
    sp(t, "{0, 0, 0}};\nstatic const x_gk x_g%dk[] = {\n", gi);
    for (int i = 0; i < p->nk; i++) {   /* (as jit.c nwc_gpu_launch) */
        const glaunch *l = &p->plan[i];
        const kern *k = &p->k[i];
        if (l->zero >= 0) sp(t, "{-1, {0, 0, 0}, {0, 0, 0}, 0, %d, 0, 0, 0, %zu},\n", l->zero, l->zbytes), nl++;
        for (int s = 0; s < l->ns; s++) sp(&args, "%d,%s", l->sl[s], (na + s) % 32 == 31 ? "\n" : "");
        for (int j = 0; j < k->npv; j++) {
            if (k->pv[j] == NWC_PV_SR) {
                refuse("the net rounds stochastically: only nearest rounding is exported");
                goto done;
            }
            sp(&vals, "0x%llxull,%s", (unsigned long long)k->pv[j], (nv + j) % 16 == 15 ? "\n" : "");
        }
        const struct { const char *n; const unsigned *g, *b; size_t shm; } part[4] = {
            {l->aname, l->agrid, l->pblock, 0}, {l->pname, l->pgrid, l->pblock, 0}, {l->name, l->grid, l->block, l->shm}, {l->fname, l->fgrid, l->fblock, 0}};
        for (int j = 0; j < 4; j++) {
            if (!part[j].n) continue;
            sp(t, "{%d, {%u, %u, %u}, {%u, %u, %u}, %zu, %d, %d, %d, %d, 0},\n", fn_index(&F, part[j].n, p->kmod[i]), part[j].g[0], part[j].g[1], part[j].g[2],
               part[j].b[0], part[j].b[1], part[j].b[2], part[j].shm, na, l->ns, nv, k->npv), nl++;
        }
        na += l->ns, nv += k->npv;
    }
    sp(t, "{0, {0, 0, 0}, {0, 0, 0}, 0, 0, 0, 0, 0, 0}};\nstatic const short x_g%dargs[] = {", gi);
    put(t, args.s ? args.s : "", args.n);
    sp(t, "0};\nstatic const uint64_t x_g%dvals[] = {", gi);
    put(t, vals.s ? vals.s : "", vals.n);
    sp(t, "0};\nstatic const int x_g%dout[] = {", gi);
    for (int j = 0; j < I->nout; j++)
        for (int r = 0; r < p->nroot; r++)
            if (!strcmp(f->rname[r], I->out[j].name)) sp(t, "%d, ", p->root[r].slot);
    sp(t, "0};\nstatic const char *const x_g%dname[] = {\n", gi);
    for (int i = 0; i < F.n; i++) cstr(t, F.v[i].name), sp(t, ",\n");
    sp(t, "0};\nstatic const x_gprog x_g%d = {x_g%dslot, %d, x_g%dk, %d, x_g%dout, %lluull, x_g%dargs, x_g%dvals, x_g%dname, %d};\n", gi, gi, p->nslot, gi, nl, gi,
       (unsigned long long)p->arena_bytes, gi, gi, gi, F.n);
    if (kernel_texts(&F)) goto done;
    /* the machine code */
    if (!mgpu_px_cubin || !mgpu_sass_set_sm) {
        refuse("this mcc's mcuda has no assembler of its own (px_cubin)");
        goto done;
    }
    G->code = mgpu_sass_set_sm(sm);
    G->ptx = o->ptx || !G->code;
    if (!G->code) fprintf(stderr, "nwc: export: no assembler of our own for compute capability %d.%d: its kernels as PTX, which the driver compiles\n", sm / 10, sm % 10);
    if (&mgpu_px_elf_abi7) mgpu_px_elf_abi7 = sm < 90;   /* (what drivers before CUDA 13 read too) */
    for (int set = !G->code; set < 1 + G->ptx; set++) {   /* 0 the machine code, 1 the same kernels' PTX */
        sb code = {0};
        static const char pad[64];
        sp(t, "static const x_img x_s%d_%dimg[] = {\n", gi, set);
        for (int i = 0; i < F.n; i++) {
            gfn *q = &F.v[i];
            char why[256] = "";
            int ptx = set;
            if (!set && mgpu_px_cubin((const char *const[]){q->ptx}, 1, &q->code, &q->ncode, nullptr, why) < 0) {
                fprintf(stderr, "nwc: export: kernel %s as PTX, which the driver compiles: our assembler: %s\n", q->name, why);
                ptx = 1, G->nptx++;
            }
            put(&code, pad, (64 - code.n % 64) % 64);
            const size_t n = ptx ? strlen(q->ptx) + 1 : q->ncode;
            sp(t, "{%d, %d, %zu, %zu},\n", i, ptx, code.n, n);
            put(&code, ptx ? q->ptx : (const char *)q->code, n);
        }
        sp(t, "{0, 0, 0, 0}};\n");
        if (leak(code.s, code.n)) {
            refuse("the kernels hold '%s', a name of this machine", leak(code.s, code.n));
            free(code.s);
            goto done;
        }
        char nm[40];
        snprintf(nm, sizeof nm, "x_s%d_%ddata", gi, set);
        data(t, nm, (const unsigned char *)code.s, code.n);
        sp(t, "#define X_S%d_%dBYTES %zuull\n", gi, set, code.n);
        free(code.s);
    }
    G->nkern = F.n, G->arena = p->arena_bytes;
    rc = 0;
done:
    for (int i = 0; i < F.n; i++) free(F.v[i].ptx), free(F.v[i].code);
    free(F.v), free(args.s), free(vals.s);
    return rc;
}

/* ---- the weights ---- */
static const char *st_name(int dt) { return dt == NT_U8 ? "U8" : dt == ST_BF16 ? "BF16" : "F32"; }
static int write_weights(const char *path, const fcapture *C)
{
    sb h = {0};
    uint64_t off = 0;
    sp(&h, "{");
    for (int i = 0; i < C->npar; i++) {
        const fparam *q = &C->par[i];
        const uint64_t n = nwc_param_bytes(q->t);
        sp(&h, "%s\"", i ? "," : "");
        for (const char *s = q->name; *s; s++) {
            if (*s == '"' || *s == '\\') put(&h, "\\", 1);
            put(&h, s, 1);
        }
        sp(&h, "\":{\"dtype\":\"%s\",\"shape\":[", st_name(nwc_param_sdt(q->t)));
        for (int d = 0; d < q->rank; d++) sp(&h, "%s%lld", d ? "," : "", (long long)q->shape[d]);
        sp(&h, "],\"data_offsets\":[%llu,%llu]}", (unsigned long long)off, (unsigned long long)(off + n));
        off += n;
    }
    sp(&h, "}");
    while (h.n % 8) sp(&h, " ");
    const uint64_t hl = h.n;
    FILE *f = fopen(path, "wb");
    int ok = f && fwrite(&hl, 8, 1, f) == 1 && fwrite(h.s, 1, h.n, f) == h.n;
    for (int i = 0; ok && i < C->npar; i++) {
        const size_t n = nwc_param_bytes(C->par[i].t);
        ok = fwrite(nwc_host_copy(C->par[i].t), 1, n, f) == n;
    }
    if (f && fclose(f)) ok = 0;
    free(h.s);
    return ok ? 0 : refuse("cannot write %s", path);
}

static void ports(sb *t, const char *name, const port *v, int n)
{
    sp(t, "static const nwcx_tensor %s[] = {\n", name);
    for (int i = 0; i < n; i++) {
        sp(t, "{"), cstr(t, v[i].name), sp(t, ", %d, %d, {", xtype(v[i].dt), v[i].sh.rank);
        for (int d = 0; d < v[i].sh.rank; d++) sp(t, "%s%lld", d ? ", " : "", (long long)v[i].sh.shape[d]);
        sp(t, "%s}, %zu},\n", v[i].sh.rank ? "" : "0", (size_t)v[i].numel * esize(v[i].dt));
    }
    sp(t, "{0, 0, 0, {0}, 0}};\n");
}
static void head_ports(sb *h, const char *label, const port *v, int n)
{
    for (int i = 0; i < n; i++) {
        sp(h, "     %s %s  %s", label, v[i].name, tname(xtype(v[i].dt)));
        for (int d = 0; d < v[i].sh.rank; d++) sp(h, "%s%lld", d ? " x " : " ", (long long)v[i].sh.shape[d]);
        sp(h, "\n");
    }
}

int nt_export_c(const char *path, const nt_export_opts *o)
{
    static const nt_export_opts none;
    if (!o) o = &none;
    const char *name = o->name ? o->name : "net";
    gen gn[GENS];
    int ngen = 0;
    for (const char *c = name; *c || c == name; c++)
        if (!((*c >= 'a' && *c <= 'z') || (*c >= 'A' && *c <= 'Z') || *c == '_' || (c > name && *c >= '0' && *c <= '9')))
            return refuse("name '%s': it begins the names of the C functions, so letters, digits and _", name);
    if (!strncmp(name, "x_", 2) || !strncmp(name, "X_", 2)) return refuse("name '%s': the file keeps x_ for itself", name);
    if (o->step) {
        const int was = nwc_backend(), want = o->targets ? o->targets : was == BK_GPU ? NT_EXPORT_CPU | NT_EXPORT_GPU : NT_EXPORT_CPU;
        nt_freeze_begin();
        if (want & NT_EXPORT_GPU) {
            nwc_set_backend(BK_GPU);
            const int own = nwc_gpu_arch() / 10;
            char *end = nullptr;
            for (const char *a = o->archs; a && *a; a = *end ? end + 1 : end) {
                const long sm = strtol(a, &end, 10);
                if (end == a || (*end && *end != ',') || sm < 80 || sm > 200 || ngen == GENS) return refuse("archs '%s': up to %d compute capabilities, as 120,89,80 for 12.0, 8.9 and 8.0", o->archs, GENS);
                for (int i = 0; i < ngen; i++)
                    if (gn[i].sm == sm) return refuse("archs '%s': %ld twice", o->archs, sm);
                gn[ngen++] = (gen){.sm = (int)sm, .ran = sm == own};
            }
            if (!ngen) gn[ngen++] = (gen){.sm = own, .ran = 1};
            for (int i = 0; i < ngen; i++) {   /* (another generation's code is compiled and planned, not run) */
                if (!gn[i].ran) nwc_set_gpu_arch(gn[i].sm * 10), nwc_freeze_dry = 1;
                const int n0 = nwc_freeze_capture().n;
                o->step(o->ctx);
                nwc_freeze_dry = 0, nwc_set_gpu_arch(0);
                const fcapture q = nwc_freeze_capture();
                if (!q.bad && q.n != n0 + 1) {
                    nwc_set_backend(was);
                    return refuse("the net ran as more than one program (several shapes, or a step in parts): export each shape by itself");
                }
                gn[i].at = n0;
            }
        }
        if (want & NT_EXPORT_CPU) nwc_set_backend(BK_CPU), o->step(o->ctx);
        nwc_set_backend(was);
    }
    const fcapture C = nwc_freeze_capture();
    if (C.bad) return refuse("%s", C.bad);
    const fprog *g = nullptr, *c = nullptr;
    for (int i = 0; i < ngen; i++) gn[i].f = &C.p[gn[i].at];
    for (int i = ngen; i < C.n; i++) {
        const fprog **q = C.p[i].p->backend == BK_GPU ? &g : &c;
        if (*q) return refuse("the net ran as more than one program (several shapes, or a step in parts): export each shape by itself");
        *q = &C.p[i];
    }
    if (ngen) g = gn[0].f;
    else if (g) gn[ngen++] = (gen){.sm = nwc_gpu_arch() / 10, .ran = 1, .f = g};
    if (!g && !c) return refuse("no step was run since nt_freeze_begin");
    static iface I, J;
    I = (iface){0}, J = (iface){0};
    if (gather(g ? g : c, o, &I)) return -1;
    for (int i = 0; o->fixed && o->fixed[i]; i++)
        if (find(I.fix, I.nfix, o->fixed[i]) < 0) return refuse("no input '%s' to fix", o->fixed[i]);
    if (!I.nin) return refuse("no input of the step has a name: nt_name(x, \"x\") those the caller gives (the others are fixed in the file)");
    for (int i = 0; i < ngen + (g && c != nullptr); i++) {   /* (each lowering has the first one's interface) */
        const fprog *b = i < ngen ? gn[i].f : c;
        if (b == g) continue;
        J = (iface){0};
        if (gather(b, o, &J) || same_ports(I.in, I.nin, J.in, J.nin, "input") || same_ports(I.fix, I.nfix, J.fix, J.nfix, "fixed input") ||
            same_ports(I.out, I.nout, J.out, J.nout, "output")) return -1;
        const int d = same_params(g, b, C.npar);
        if (d >= 0) return refuse("the net's programs for two devices differ: parameter '%s' is in one only", C.par[d].name);
    }
    if (!c) fprintf(stderr, "nwc: export: no CPU kernels in %s (the CPU was not asked for): it runs on a GPU only\n", path);

    sb k = {0}, t = {0}, h = {0}, out = {0};
    uint64_t carena = 0, parb = 0, wb = 0;
    int rc = -1, nset = 0;
    char wpath[1300] = "";
    for (int i = 0; i < C.npar; i++) parb += nwc_param_bytes(C.par[i].t);
    if (c && emit_cpu(&k, &t, c, &I, &carena)) goto done;
    if (!c) sp(&t, "#define X_CPU 0, 0, 0, 0, 0, 0, 0\n");
    for (int i = 0; i < ngen; i++)
        if (emit_gpu(&t, &gn[i], i, &I, o)) goto done;
    ports(&t, "x_in", I.in, I.nin), ports(&t, "x_out", I.out, I.nout);
    sp(&t, "static const x_param x_par[] = {\n");
    for (int i = 0; i < C.npar; i++) {
        const fparam *q = &C.par[i];
        const int dt = nwc_param_sdt(q->t);
        if (q->rank > 8) { refuse("parameter '%s' has %d axes", q->name, q->rank); goto done; }
        sp(&t, "{"), cstr(&t, q->name), sp(&t, ", %s, %d, {", dt == ST_BF16 ? "X_BF16" : dt == NT_U8 ? "2" : "0", q->rank);
        for (int d = 0; d < q->rank; d++) sp(&t, "%s%lld", d ? ", " : "", (long long)q->shape[d]);
        sp(&t, "%s}, %lld, %llu},\n", q->rank ? "" : "0", (long long)q->numel, (unsigned long long)wb);
        wb += (nwc_param_bytes(q->t) + 63) / 64 * 64;
    }
    sp(&t, "{0, 0, 0, {0}, 0, 0}};\n");
    if (I.nfix) {
        unsigned char *b = calloc(1, I.fixbytes);
        sp(&t, "static const x_fixed x_fix[] = {\n");
        for (int i = 0; i < I.nfix; i++) {
            const size_t n = (size_t)I.fix[i].numel * esize(I.fix[i].dt);
            memcpy(b + I.fix[i].off, I.fix[i].fixed, n);
            sp(&t, "{%llu, %zu},\n", (unsigned long long)I.fix[i].off, n);
        }
        sp(&t, "{0, 0}};\n");
        data(&t, "x_fixdata", b, I.fixbytes);
        free(b);
    }
    if (o->embed && wb > 1500000000ull) { refuse("%.0f MB of weights in a C file: 1500 MB at most (Windows programs end at 2 GB); leave opts.embed out", (double)wb / 1e6); goto done; }
    if (o->embed && wb > 400000000ull) fprintf(stderr, "nwc: export: %.0f MB of weights in the C file: measured up to 400 MB with MSVC (1600 MB: not done after 26 minutes)\n", (double)wb / 1e6);
    if (o->embed && C.npar) {
        unsigned char *b = calloc(1, wb);
        uint64_t at = 0;
        if (!b) { refuse("out of memory"); goto done; }
        for (int i = 0; i < C.npar; i++) {
            const size_t n = nwc_param_bytes(C.par[i].t);
            memcpy(b + at, nwc_host_copy(C.par[i].t), n), at += (n + 63) / 64 * 64;
        }
        data(&t, "x_wdata", b, wb);
        free(b);
    } else if (C.npar) {
        if (o->weights) snprintf(wpath, sizeof wpath, "%s", o->weights);
        else {
            const size_t n = strlen(path), cut_ = n > 2 && !strcmp(path + n - 2, ".c") ? n - 2 : n;
            snprintf(wpath, sizeof wpath, "%.*s.safetensors", (int)cut_, path);
        }
        if (write_weights(wpath, &C)) goto done;
    }
    if (g) {
        sp(&t, "static const x_gset x_sets[] = {\n");
        for (int i = 0; i < ngen; i++) {
            const gen *G = &gn[i];
            if (G->code) sp(&t, "{%d, 0, &x_g%d, x_s%d_0img, %d, x_s%d_0data, X_S%d_0BYTES},\n", G->sm, i, i, G->nkern, i, i), nset++;
            if (G->ptx) sp(&t, "{%d, %d, &x_g%d, x_s%d_1img, %d, x_s%d_1data, X_S%d_1BYTES},\n", G->sm, G->sm >= 90 ? 2 : 1, i, i, G->nkern, i, i), nset++;
        }
        sp(&t, "{0, 0, 0, 0, 0, 0, 0}};\n");
    }
    sp(&t, "static const x_model x_net = {x_in, x_out, %d, %d, x_par, %d, %s, %d, %s, %lluull, %s, %lluull, X_CPU, %s, %d};\n"
           "static const x_model *x_the_model(void) { return &x_net; }\n",
       I.nin, I.nout, C.npar, I.nfix ? "x_fix" : "0", I.nfix, I.nfix ? "x_fixdata" : "0", (unsigned long long)I.fixbytes, o->embed && C.npar ? "x_wdata" : "0",
       (unsigned long long)(o->embed ? wb : 0), g ? "x_sets" : "0", nset);

    /* the head */
    const char *base = strrchr(path, '/') ? strrchr(path, '/') + 1 : path, *wbase = strrchr(wpath, '/') ? strrchr(wpath, '/') + 1 : wpath;
    sp(&h, "/* %s: a neural net in one C file, written by nwc (github.com/SuperOptimizer/nwc). It needs a C11 compiler and nothing else%s.\n", name,
       g ? ";\n   on a GPU, NVIDIA's driver" : "");
    if (o->about) comment(&h, "", o->about);
    if (o->license) comment(&h, "Licence of the weights: ", o->license);
    sp(&h, "\n   What it takes and gives (raw arrays, row-major):\n");
    head_ports(&h, "in ", I.in, I.nin), head_ports(&h, "out", I.out, I.nout);
    int nn = 0;
    for (int i = 0; i < I.nfix; i++) nn += !I.fix[i].named;
    if (I.nfix > nn) {
        sp(&h, "   Fixed in this file as the net had them when it was written:\n");
        for (int i = 0; i < I.nfix; i++)
            if (I.fix[i].named) head_ports(&h, "    ", &I.fix[i], 1);
    }
    if (nn) sp(&h, "   (and %d inputs without a name, tables the net makes for itself)\n", nn);
    sp(&h, "\n   Weights: %.1f MB, %s%s\n", (double)parb / 1e6, !C.npar ? "none" : o->embed ? "in this file" : "in a safetensors file, written beside this one as ", wbase);
    sp(&h, "   Runs on:\n");
    for (int i = 0; i < ngen; i++) {
        const gen *G = &gn[i];
        const int a = G->sm / 10, d = G->sm % 10;
        if (G->code) {
            sp(&h, "     GPUs of compute capability %d.%d: machine code (%s); %.0f MB of the GPU's memory\n", a, d,
               G->ran ? "nwc ran the same kernels when it wrote this file" : "compiled, not run", (double)(G->arena + parb + I.fixbytes) / 1e6);
            if (G->nptx) sp(&h, "       (%d of its %d kernels are PTX text, which the driver compiles when the net is opened)\n", G->nptx, G->nkern);
        }
        if (G->ptx) sp(&h, "     GPUs of compute capability %d.%d%s: PTX, which the driver compiles when the net is opened (compiled, not run); %.0f MB of the GPU's memory\n",
                       a, d, G->sm >= 90 ? " alone" : " and later", (double)(G->arena + parb + I.fixbytes) / 1e6);
    }
    if (c) sp(&h, "     CPUs, %.0f MB of memory; x86-64 ones need AVX2 and FMA, unless compiled with -DNWCX_NO_AVX2\n", (double)(carena + parb + I.fixbytes) / 1e6);
    else sp(&h, "     (no CPU kernels)\n");
    sp(&h, "\n   Compile:   cc -O2 %s -o %s -lm -ldl -lpthread          (gcc, clang; Linux)\n"
           "              clang -O2 %s -o %s.exe                       (Windows)\n"
           "              cl /O2 /std:c11 /arch:AVX2 %s               (Windows, MSVC)\n"
           "   Run:       ./%s run%s%s",
       base, name, base, name, base, name, wpath[0] ? " --weights " : "", wpath[0] ? wbase : "");
    for (int i = 0; i < I.nin; i++) sp(&h, " --in %s=FILE", I.in[i].name);
    for (int i = 0; i < I.nout; i++) sp(&h, " --out %s=FILE", I.out[i].name);
    sp(&h, "\n              [--device auto|gpu|cpu] [--bench N]; an --out left out is not written\n"
           "   Leave out: -DNWCX_NO_MAIN the program%s */\n",
       c && g ? ", -DNWCX_NO_CPU the CPU's kernels" : "");

    if (leak(h.s, h.n) || (k.s && leak(k.s, k.n))) {
        refuse("the file would hold '%s', a name of this machine", leak(h.s, h.n) ? leak(h.s, h.n) : leak(k.s, k.n));
        goto done;
    }
    /* the template with these in it, nwcx_ as the net's name; without carriage returns, which git puts into it on Windows (core.autocrlf) */
    {
        char *one = strdup(nwc_one_c), *w = one;
        for (const char *r = one; *r; r++) if (*r != '\r') *w++ = *r;
        *w = 0;
        const char *s = one, *mark[3] = {"/*@HEADER@*/\n", "/*@KERNELS@*/\n", "/*@TABLES@*/\n"};
        const sb *with[3] = {&h, &k, &t};
        for (int i = 0; i < 3; i++) {
            const char *m = strstr(s, mark[i]);
            if (!m) { refuse("frozen/one.c has no %s", mark[i]), free(one); goto done; }
            put(&out, s, (size_t)(m - s));
            if (with[i]->n) put(&out, with[i]->s, with[i]->n);
            s = m + strlen(mark[i]);
        }
        put(&out, s, strlen(s)), free(one);
        char low[140], up[140];
        snprintf(low, sizeof low, "%.120s_", name), snprintf(up, sizeof up, "%.120s_", name);
        for (char *q = up; *q; q++) *q = (char)(*q >= 'a' && *q <= 'z' ? *q - 32 : *q);
        out.s = subst(out.s, "nwcx_", low), out.s = subst(out.s, "NWCX_", up);
        out.n = strlen(out.s);
    }
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(out.s, 1, out.n, f) != out.n) { refuse("cannot write %s", path); if (f) fclose(f); goto done; }
    if (fclose(f)) { refuse("cannot write %s", path); goto done; }
    rc = 0;
done:
    free(k.s), free(t.s), free(h.s), free(out.s);
    return rc;
}
