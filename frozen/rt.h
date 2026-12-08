/* The runtime of a frozen program (src/freeze.c writes the tables, model.c, around it): programs as tables of launches over a
   planned arena, parameters by name with checkpoint load / save, one step at a time. No compiler, no JIT. */
#pragma once
#include <stddef.h>
#include <stdint.h>

enum { FZ_TEMP, FZ_INPUT, FZ_PARAM };
enum { FZ_F32, FZ_I32, FZ_U8 };   /* an input's or output's type (nt_dtype) */

typedef struct { int kind, dt, param; int64_t numel; size_t off, bytes; const char *name, *dflt; } fz_slot;   /* dflt: captured input file */
typedef struct {
    int zero;                      /* slot to clear before the launch, or -1 */
    size_t zbytes;
    unsigned grid[3], block[3];    /* GPU */
    size_t shm;
    int64_t ntask;                 /* CPU: the work items the pool splits */
    int serial;                    /* CPU: one thread (scatter-adds) */
} fz_kern;
typedef struct { int kind, slot, param, dt; int64_t numel; const char *name; } fz_root;   /* kind 0 output, 1 assignment to parameter `param` */
typedef struct {
    const char *name;
    int nslot, nk, nroot, ninput;
    const fz_slot *slot;
    const fz_kern *k;
    const fz_root *root;
    const int *input_slot;         /* the slots of the inputs, in order */
    size_t arena_bytes;
    void (*const *cpu)(void *const *, int64_t, int64_t);                              /* CPU kernels */
    void (*gpu)(int ki, const unsigned *grid, const unsigned *block, size_t shm, void *stream, void *const *B);   /* GPU: launch kernel ki */
    void *(*libm)(void);           /* CPU: the table the kernels take their math from */
} fz_prog;
typedef struct { const char *name; int rank; int64_t shape[8]; int64_t numel; } fz_param;
typedef struct {                   /* nt_infer_volume's plan */
    int cin, cout;
    int64_t T[3], align[3], num[3], den[3], vlo[3], vhi[3];
    double overlap, sigma;
    int gauss;
} fz_volplan;
typedef struct { int kind; double lr, adam_lr, beta1, beta2; int64_t t; } fz_optplan;   /* kind -1: none */

extern const int fz_gpu, fz_nprogs, fz_nparams;
extern const fz_prog fz_progs[];
extern const fz_param fz_params[];
extern const fz_volplan *const fz_volume;
extern const fz_optplan fz_optim;

typedef struct fz_state fz_state;
/* parameters: storage for fz_params (zero), then values by name from a checkpoint (nwc or safetensors; tensors the program does not
   have are skipped, a different shape fails) and the optimiser's metadata (fz_meta) */
extern struct fz_meta { int64_t t; double lr, adam_lr, beta1, beta2; } fz_meta;
int fz_load(const char *path);
int fz_save(const char *path);          /* the nwc format, with fz_meta */
fz_state *fz_open(int prog);
/* one step: inputs[i] the host data of input i (its own type), out[j] the j-th output as floats */
int fz_step(fz_state *, const void *const *inputs, float *const *out);
const fz_prog *fz_prog_of(const fz_state *);
void *fz_read_file(const char *path, size_t *n);   /* malloc'd, or null */
const char *fz_path(const char *rel);              /* rel next to the executable */

void nwc_fail(const char *fmt, ...) __attribute__((noreturn, format(printf, 1, 2)));
int nwc_threads(void);
void nwc_pfor(int64_t n, int64_t grain, void (*fn)(void *, int64_t, int64_t), void *ctx);
int fz_main(int argc, char **argv);
