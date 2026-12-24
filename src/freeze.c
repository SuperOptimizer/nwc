/* Freezing: the programs a run compiled, written as a standalone program that builds with mcc alone and runs without the compiler.
   nt_freeze_begin() makes jit.c report each run's program and its bound leaves (nwc_freeze_note); nt_freeze_write(dir) then writes
     p<i>.c | p<i>.cu   the program's kernels as the JIT compiled them (tile, schedule and variant choices baked in), the .cu with a
                        launcher per program: kernels called with <<< >>> from a switch, so mcc builds them ahead of time
     model.c            the tables: slots (kind, offset in the arena, parameter), launches (grid, block, shared memory, the slot to
                        clear first; CPU: the work items), roots (outputs, parameter assignments), parameters, the volume plan
     rt.c rt.h main.c   the runtime (frozen/), pool.c data.c nt.h nt_data.h: the CPU pool and the zarr reader, from this tree
     Makefile           mcc, nothing else; params.nwc: the parameters at the time; in/: the captured inputs
   The tables are what jit.c works out each time a program is built (plan_gpu, run_cpu): nothing is left to decide at run time. */
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "freeze.h"

int nwc_freeze_on, nwc_freeze_dry;
extern const struct { const char *name, *text; size_t n; } nwc_frozen_files[];
int nwc_c_split(const kern *k);
int64_t nwc_c_gemm_tasks(const kern *k);
int nwc_c_gemm_ks(const kern *k);

/* names of step tensors: interned, so a name set every step does not grow */
void nt_name(nt t, const char *name)
{
    static char **tab;
    static int n, cap;
    if (t->kind == NODE_PERSIST || !name) return;
    for (int i = 0; i < n; i++)
        if (!strcmp(tab[i], name)) return (void)(t->name = tab[i]);
    if (n == cap) tab = realloc(tab, (size_t)(cap = cap ? 2 * cap : 16) * sizeof *tab);
    t->name = tab[n++] = strdup(name);
}

static fprog *fp;
static int nfp, capfp;
static fparam *fpar;
static int nfpar, capfpar;
static char *bad;           /* why the capture cannot be frozen */

static int param_index(const nt_node *t)
{
    for (int i = 0; i < nfpar; i++)
        if (!strcmp(fpar[i].name, t->name)) return i;
    if (nfpar == capfpar) fpar = realloc(fpar, (size_t)(capfpar = capfpar ? 2 * capfpar : 16) * sizeof *fpar);
    fparam *q = &fpar[nfpar];
    q->name = strdup(t->name), q->rank = t->rank, q->numel = nwc_numel(t), q->t = (nt_node *)t;
    memcpy(q->shape, t->shape, sizeof q->shape);
    return nfpar++;
}

static void clear(void)
{
    for (int i = 0; i < nfp; i++) {
        fprog *f = &fp[i];
        for (int s = 0; s < f->p->nslot; s++) free(f->sname[s]), free(f->indata[s]);
        for (int r = 0; r < f->p->nroot; r++) free(f->rname[r]);
        free(f->sname), free(f->sparam), free(f->indata), free(f->rname), free(f->rparam), free(f->sshape), free(f->named), free(f->rshape);
    }
    for (int i = 0; i < nfpar; i++) free(fpar[i].name);
    free(fp), free(fpar), free(bad);
    fp = nullptr, fpar = nullptr, bad = nullptr, nfp = capfp = nfpar = capfpar = 0;
}
void nt_freeze_begin(void)
{
    clear();
    nwc_freeze_on = 1;
}
void nwc_freeze_reset(void)
{
    nwc_freeze_on = 0;
    clear();
}

fcapture nwc_freeze_capture(void) { return (fcapture){fp, nfp, fpar, nfpar, bad}; }

#define MAX_DEFAULT_INPUT (64u << 20)
static void fail(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void fail(const char *fmt, ...)
{
    if (bad) return;
    char b[300];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    bad = strdup(b);
}

void nwc_freeze_note(jprog *p, nt_node *const *leaf, int nleaf, int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets)
{
    (void)kinds;
    fprog *f = nullptr;
    for (int i = 0; i < nfp; i++)
        if (fp[i].p == p) f = &fp[i];
    if (!f) {
        if (nfp == capfp) fp = realloc(fp, (size_t)(capfp = capfp ? 2 * capfp : 4) * sizeof *fp);
        f = &fp[nfp++];
        *f = (fprog){.p = p};
        f->sname = calloc((size_t)p->nslot + 1, sizeof *f->sname), f->sparam = calloc((size_t)p->nslot + 1, sizeof *f->sparam);
        f->indata = calloc((size_t)p->nslot + 1, sizeof *f->indata);
        f->rname = calloc((size_t)p->nroot + 1, sizeof *f->rname), f->rparam = calloc((size_t)p->nroot + 1, sizeof *f->rparam);
        f->named = calloc((size_t)p->nslot + 1, 1), f->sshape = calloc((size_t)p->nslot + 1, sizeof *f->sshape), f->rshape = calloc((size_t)p->nroot + 1, sizeof *f->rshape);
        if (p->nxf) fail("a program planned with host offload (nt_set_vram) cannot be frozen");
        if (nwc_backend() == BK_REF) fail("freezing needs the cpu or gpu backend");
        int li = 0;
        for (int s = 0; s < p->nslot; s++) {
            const jslot *q = &p->slot[s];
            if (q->kind == SB_TEMP) continue;
            if (li >= nleaf) break;
            nt_node *t = leaf[li++];
            if (q->kind == SB_PARAM) f->sname[s] = strdup(t->name), f->sparam[s] = param_index(t);
            else if (q->kind == SB_INPUT) {
                char nm[32];
                snprintf(nm, sizeof nm, "in%d", f->ninput);
                f->sname[s] = strdup(t->name ? t->name : nm), f->ninput++;
                f->named[s] = t->name != nullptr, f->sshape[s].rank = t->rank, memcpy(f->sshape[s].shape, t->shape, sizeof t->shape);
            } else fail("a step reads a tensor realised by an earlier step (nt_read): not frozen");
        }
        for (int r = 0, j = 0; r < p->nroot; r++) {
            const jroot *q = &p->root[r];
            char nm[32];
            snprintf(nm, sizeof nm, "out%d", j);
            f->rshape[r].rank = roots[r]->rank, memcpy(f->rshape[r].shape, roots[r]->shape, sizeof roots[r]->shape);
            if (q->kind == 0) f->rname[r] = strdup(roots[r]->name ? roots[r]->name : nm), j++;
            else if (q->kind == 1) f->rname[r] = strdup(targets[r]->name), f->rparam[r] = param_index(targets[r]);
            else fail("a step reads a tensor into a later step (nt_read): not frozen");
        }
    }
    int li = 0;   /* the inputs' data, as of this run */
    for (int s = 0; s < p->nslot && li < nleaf; s++) {
        const jslot *q = &p->slot[s];
        if (q->kind == SB_TEMP) continue;
        nt_node *t = leaf[li++];
        const size_t bytes = nwc_slot_bytes(q);
        if (q->kind != SB_INPUT || bytes > MAX_DEFAULT_INPUT || !t->raw) continue;
        if (!f->indata[s]) f->indata[s] = malloc(bytes ? bytes : 1);
        memcpy(f->indata[s], t->raw, bytes);
    }
    (void)nr;
}

/* ---- writing ---- */
typedef struct { char *s; size_t n, cap; } sb;
static void sp(sb *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void sp(sb *b, const char *fmt, ...)
{
    va_list ap;
    for (;;) {
        va_start(ap, fmt);
        const int w = vsnprintf(b->s ? b->s + b->n : nullptr, b->cap - b->n, fmt, ap);
        va_end(ap);
        if (w >= 0 && b->n + (size_t)w < b->cap) return (void)(b->n += (size_t)w);
        b->s = realloc(b->s, b->cap = b->cap * 2 + (size_t)(w > 0 ? w : 0) + 4096);
    }
}
static int put(const char *dir, const char *name, const void *data, size_t n)
{
    char path[1400];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(data, 1, n, f) != n || fclose(f)) return fprintf(stderr, "nwc: freeze: cannot write %s\n", path), -1;
    return 0;
}
static void cname(char *dst, size_t n, const char *s)   /* a file-name safe form */
{
    size_t i = 0;
    for (; *s && i + 1 < n; s++) dst[i++] = (*s >= '0' && *s <= '9') || (*s >= 'a' && *s <= 'z') || (*s >= 'A' && *s <= 'Z') ? *s : '_';
    dst[i] = 0;
}
static void cstr(sb *b, const char *s)
{
    sp(b, "\"");
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') sp(b, "\\%c", *s);
        else if ((unsigned char)*s < 32) sp(b, "\\%03o", *s);
        else sp(b, "%c", *s);
    }
    sp(b, "\"");
}
static size_t esize(nt_dtype dt) { return dt == NT_U8 ? 1 : (int)dt == ST_BF16 ? 2 : 4; }
static int64_t prod(const int64_t *v, int n)
{
    int64_t r = 1;
    for (int i = 0; i < n; i++) r *= v[i];
    return r;
}

/* the CUDA source: kernels renamed p<i>_k<n> (programs share a link), then the launcher */
static char *cu_source(const jprog *p, int pi)
{
    char *src = nwc_kc_lits(nwc_emit_cu(p));   /* (its sizes as literals: the frozen program launches with its buffers only) */
    sb b = {0};
    sp(&b, "#include <cuda_runtime.h>\n");
    const char *s = src, *g;
    char pfx[24];
    snprintf(pfx, sizeof pfx, "p%d_", pi);
    while ((g = strstr(s, "__global__"))) {
        const char *q = g + 10;
        for (;; q++) {   /* the kernel's name: " k<digits>(" or " k<digits>_f(" (conv_cu.c stats_fin) */
            if (!*q) break;
            if (*q == 'k' && (q[-1] == ' ' || q[-1] == '\t') && q[1] >= '0' && q[1] <= '9') {
                const char *d = q + 1;
                while (*d >= '0' && *d <= '9') d++;
                if (*d == '(' || !strncmp(d, "_f(", 3) || !strncmp(d, "_p(", 3) || !strncmp(d, "_a(", 3)) break;
            }
        }
        if (!*q) break;
        sp(&b, "%.*s%s", (int)(q - s), s, pfx);
        s = q;
    }
    sp(&b, "%s\n", s);
    free(src);
    nwc_gpu_plan((jprog *)p);
    sp(&b, "extern \"C\" void p%d_launch(int ki, const unsigned *g, const unsigned *b, size_t shm, void *stream, void *const *B)\n{\n    switch (ki) {\n", pi);
    for (int i = 0; i < p->nk; i++) {
        const glaunch *l = &p->plan[i];
        sp(&b, "    case %d: ", i);
        if (l->aname) {   /* (nvfp4's operand maxima, before the preparation that reads them: emit.c emit_cu_gemm_amax) */
            sp(&b, "p%d_k%d_a<<<dim3(%u, %u, %u), dim3(%u, %u, %u), 0, (cudaStream_t)stream>>>(", pi, i, l->agrid[0], l->agrid[1], l->agrid[2], l->pblock[0],
               l->pblock[1], l->pblock[2]);
            for (int a = 0; a < l->ns; a++) sp(&b, "%sB[%d]", a ? ", " : "", l->sl[a]);
            sp(&b, ");\n        ");
        }
        if (l->pname) {   /* (its preparation before it: attn_cu.c attn_prep) */
            sp(&b, "p%d_k%d_p<<<dim3(%u, %u, %u), dim3(%u, %u, %u), 0, (cudaStream_t)stream>>>(", pi, i, l->pgrid[0], l->pgrid[1], l->pgrid[2], l->pblock[0],
               l->pblock[1], l->pblock[2]);
            for (int a = 0; a < l->ns; a++) sp(&b, "%sB[%d]", a ? ", " : "", l->sl[a]);
            sp(&b, ");\n        ");
        }
        sp(&b, "p%d_k%d<<<dim3(g[0], g[1], g[2]), dim3(b[0], b[1], b[2]), shm, (cudaStream_t)stream>>>(", pi, i);
        for (int a = 0; a < l->ns; a++) sp(&b, "%sB[%d]", a ? ", " : "", l->sl[a]);
        if (l->fname) {   /* (its finish after it: conv_cu.c stats_fin, emit.c emit_cu_gemm_fin) */
            sp(&b, ");\n        p%d_k%d_f<<<dim3(%u, %u, %u), dim3(%u, %u, %u), 0, (cudaStream_t)stream>>>(", pi, i, l->fgrid[0], l->fgrid[1], l->fgrid[2],
               l->fblock[0], l->fblock[1], l->fblock[2]);
            for (int a = 0; a < l->ns; a++) sp(&b, "%sB[%d]", a ? ", " : "", l->sl[a]);
        }
        sp(&b, "); break;\n");
    }
    sp(&b, "    default: break;\n    }\n}\n");
    return b.s;
}
static char *c_source(const jprog *p, int pi)
{
    char *src = nwc_emit_c(p);
    sb b = {0};
    sp(&b, "#define nwc_kernels p%d_kernels\n#define nwc_libm p%d_libm\n%s\nvoid *p%d_libm_ptr(void) { return &nwc_libm; }\n", pi, pi, src, pi);
    free(src);
    return b.s;
}

static int first_input(const jprog *p)
{
    for (int s = 0; s < p->nslot; s++)
        if (p->slot[s].kind == SB_INPUT) return s;
    return -1;
}
static void emit_program(sb *m, int pi, const fprog *f, int gpu, const char *dir, int volume)
{
    const jprog *p = f->p;
    sp(m, "/* program %d: %d slots, %d kernels, arena %zu bytes */\nstatic const fz_slot p%d_slot[] = {\n", pi, p->nslot, p->nk, p->arena_bytes, pi);
    for (int s = 0; s < p->nslot; s++) {
        const jslot *q = &p->slot[s];
        char dflt[200] = "";
        if (q->kind == SB_INPUT && f->indata[s] && !(volume && pi == 0 && s == first_input(p))) {   /* (a volume's tiles come from the zarr) */
            char fn[96], path[1400];
            cname(fn, sizeof fn, f->sname[s]);
            snprintf(dflt, sizeof dflt, "in/p%d.%s.bin", pi, fn);
            snprintf(path, sizeof path, "%s/in", dir);
            mkdir(path, 0755);
            put(dir, dflt, f->indata[s], nwc_slot_bytes(q));
        }
        sp(m, "    {%d, %d, %d, %lld, %zu, %zu, ", q->kind == SB_TEMP ? 0 : q->kind == SB_INPUT ? 1 : 2, (int)q->dt, f->sparam[s], (long long)q->numel,
           q->kind == SB_TEMP || (gpu && q->kind == SB_INPUT) ? q->off : (size_t)0, nwc_slot_bytes(q));
        if (f->sname[s]) cstr(m, f->sname[s]);
        else sp(m, "0");
        sp(m, ", ");
        if (dflt[0]) cstr(m, dflt);
        else sp(m, "0");
        sp(m, "},\n");
    }
    sp(m, "    {0}};\nstatic const int p%d_in[] = {", pi);
    for (int s = 0; s < p->nslot; s++)
        if (p->slot[s].kind == SB_INPUT) sp(m, "%d, ", s);
    sp(m, "0};\nstatic const fz_kern p%d_k[] = {\n", pi);
    for (int i = 0; i < p->nk; i++) {
        const kern *k = &p->k[i];
        int zero = -1;
        size_t zbytes = 0;
        int64_t ntask = 0;
        int serial = 0;
        unsigned grid[3] = {1, 1, 1}, block[3] = {1, 1, 1};
        size_t shm = 0;
        if (gpu) {
            const glaunch *l = &p->plan[i];
            memcpy(grid, l->grid, sizeof grid), memcpy(block, l->block, sizeof block), shm = l->shm, zero = l->zero, zbytes = l->zbytes;
        } else {
            if (k->kind == K_SCATTER) zero = k->out, serial = 1;
            if (k->kind == K_MX4) ntask = p->slot[k->out].numel / 32;
            else if (k->kind == K_QST) ntask = prod(k->shape, k->rank);
            else if (k->kind == K_GEMM) {
                ntask = nwc_c_gemm_tasks(k);
                if (nwc_c_gemm_ks(k) > 1) zero = k->out;
            } else ntask = prod(k->shape, nwc_c_split(k));
            if (zero >= 0) zbytes = (size_t)p->slot[k->out].numel * esize(p->slot[k->out].dt);
        }
        sp(m, "    {%d, %zu, {%u, %u, %u}, {%u, %u, %u}, %zu, %lld, %d},\n", zero, zero >= 0 ? zbytes : (size_t)0,
           grid[0], grid[1], grid[2], block[0], block[1], block[2], shm, (long long)ntask, serial);
    }
    sp(m, "    {0}};\nstatic const fz_root p%d_root[] = {\n", pi);
    for (int r = 0; r < p->nroot; r++) {
        const jroot *q = &p->root[r];
        sp(m, "    {%d, %d, %d, %d, %lld, ", q->kind, q->slot, f->rparam[r], (int)p->slot[q->slot].dt, (long long)p->slot[q->slot].numel);
        cstr(m, f->rname[r]);
        sp(m, "},\n");
    }
    sp(m, "    {0}};\n");
    if (gpu) sp(m, "extern void p%d_launch(int, const unsigned *, const unsigned *, size_t, void *, void *const *);\n", pi);
    else sp(m, "extern void (*const p%d_kernels[])(void *const *, int64_t, int64_t);\nextern void *p%d_libm_ptr(void);\n", pi, pi);
}

int nt_freeze_write(const char *dir, const nt_freeze_opts *o)
{
    static const nt_freeze_opts none;
    if (!o) o = &none;
    if (bad) return fprintf(stderr, "nwc: freeze: %s\n", bad), -1;
    if (!nfp) return fprintf(stderr, "nwc: freeze: no program was run since nt_freeze_begin\n"), -1;
    const int gpu = nwc_backend() == BK_GPU;
    if (mkdir(dir, 0755) && errno != EEXIST) return fprintf(stderr, "nwc: freeze: cannot make %s\n", dir), -1;
    for (int i = 0; nwc_frozen_files[i].name; i++)
        if (put(dir, nwc_frozen_files[i].name, nwc_frozen_files[i].text, nwc_frozen_files[i].n)) return -1;
    sb m = {0};
    sp(&m, "/* a frozen program, written by nwc (src/freeze.c) */\n#include \"rt.h\"\n");
    for (int i = 0; i < nfp; i++) {
        char name[32];
        snprintf(name, sizeof name, "kern%d.%s", i, gpu ? "cu" : "c");
        char *src = gpu ? cu_source(fp[i].p, i) : c_source(fp[i].p, i);
        const int rc = put(dir, name, src, strlen(src));
        free(src);
        if (rc) return -1;
        emit_program(&m, i, &fp[i], gpu, dir, o->volume != nullptr);
    }
    sp(&m, "const int fz_gpu = %d, fz_nprogs = %d, fz_nparams = %d;\nconst fz_prog fz_progs[] = {\n", gpu, nfp, nfpar);
    for (int i = 0; i < nfp; i++) {
        const jprog *p = fp[i].p;
        sp(&m, "    {\"p%d\", %d, %d, %d, %d, p%d_slot, p%d_k, p%d_root, p%d_in, %zu, ", i, p->nslot, p->nk, p->nroot, fp[i].ninput, i, i, i, i, p->arena_bytes);
        if (gpu) sp(&m, "0, p%d_launch, 0},\n", i);
        else sp(&m, "p%d_kernels, 0, p%d_libm_ptr},\n", i, i);
    }
    sp(&m, "    {0}};\nconst fz_param fz_params[] = {\n");
    for (int i = 0; i < nfpar; i++) {
        sp(&m, "    {");
        cstr(&m, fpar[i].name);
        sp(&m, ", %d, {", fpar[i].rank);
        for (int d = 0; d < NT_MAXDIM; d++) sp(&m, "%lld, ", (long long)fpar[i].shape[d]);
        sp(&m, "}, %lld},\n", (long long)fpar[i].numel);
    }
    sp(&m, "    {0}};\n");
    if (o->volume) {
        const nt_vol_opts *v = o->volume;
        sp(&m, "static const fz_volplan vol = {%d, %d, {%lld, %lld, %lld}, {%lld, %lld, %lld}, {%lld, %lld, %lld}, {%lld, %lld, %lld}, {%lld, %lld, %lld}, "
               "{%lld, %lld, %lld}, %.17g, %.17g, %d};\nconst fz_volplan *const fz_volume = &vol;\n",
           v->cin, v->cout, (long long)v->tile_used[0], (long long)v->tile_used[1], (long long)v->tile_used[2], (long long)v->align[0], (long long)v->align[1],
           (long long)v->align[2], (long long)v->scale_num[0], (long long)v->scale_num[1], (long long)v->scale_num[2], (long long)v->scale_den[0],
           (long long)v->scale_den[1], (long long)v->scale_den[2], (long long)v->valid_lo[0], (long long)v->valid_lo[1], (long long)v->valid_lo[2],
           (long long)v->valid_hi[0], (long long)v->valid_hi[1], (long long)v->valid_hi[2], v->overlap, v->sigma > 0 ? v->sigma : 0.125,
           v->blend == NT_BLEND_GAUSS);
    } else sp(&m, "const fz_volplan *const fz_volume = 0;\n");
    if (o->opt) sp(&m, "const fz_optplan fz_optim = {%d, %.17g, %.17g, %.17g, %.17g, %lld};\n", o->opt->kind, o->opt->lr, o->opt->kind == NT_MUON || o->opt->kind == NT_NORMUON ? o->opt->adam_lr : o->opt->lr,
                   o->opt->beta1, o->opt->beta2, (long long)o->opt->t);
    else sp(&m, "const fz_optplan fz_optim = {-1, 0.001, 0.001, 0.9, 0.999, 0};\n");
    if (put(dir, "model.c", m.s, m.n)) return -1;
    free(m.s);
    /* the Makefile: mcc and nothing else */
#ifdef __mcc_windows__
#define HOST "windows-x64"
#define PROG "prog.exe"
#else
#define HOST "linux-x64"
#define PROG "prog"
#endif
    const char *mcc = nwc_mcc_path(), *arch = nwc_cuda_arch_flag();
    sb mk = {0};
    sp(&mk, "# a frozen program (nwc src/freeze.c): `make` builds ./prog with mcc alone; no libnwc, no JIT at run time\n"
            "MCC = %s\nCUDA = $(dir $(MCC))cuda\nEXT = $(dir $(MCC))" HOST "/ext\n"
            "CFLAGS := -static -std=c23 -O2 -march=native -ffast-math -pthread -D_GNU_SOURCE -DNWC_FROZEN%s -I. -isystem $(CUDA)/include -isystem $(EXT)/include\n"
            "LIBS := %s-L$(EXT)/lib -lblosc -lzstd -llz4 -lz -lm -lpthread\nOBJS := main.o rt.o pool.o data.o model.o",
       mcc, gpu ? " -DFZ_GPU" : "", gpu ? "-L$(CUDA)/lib64 -lcudart " : "");
    for (int i = 0; i < nfp; i++) sp(&mk, " kern%d.o", i);
    sp(&mk, "\n" PROG ": $(OBJS)\n\t$(MCC) $(CFLAGS) -o $@ $(OBJS) $(LIBS)\n%%.o: %%.c rt.h\n\t$(MCC) $(CFLAGS) -c $< -o $@\n");
    if (gpu) sp(&mk, "kern%%.o: kern%%.cu\n\t$(MCC) -O3 -isystem $(CUDA)/include -include $(CUDA)/include/mcuda_device.h %s --cuda-fast-math -c $< -o $@\n", arch);
    else sp(&mk, "kern%%.o: kern%%.c\n\t$(MCC) -O3 -march=native -ffast-math -c $< -o $@\n");
    sp(&mk, "clean:\n\trm -f " PROG " *.o\n.PHONY: clean\n");
    if (put(dir, "Makefile", mk.s, mk.n)) return -1;
    free(mk.s);
    if (!o->no_params) {
        char path[1400];
        snprintf(path, sizeof path, "%s/params.nwc", dir);
        if (nt_save_opt(path, o->opt)) return fprintf(stderr, "nwc: freeze: cannot write %s\n", path), -1;
    }
    return 0;
}
