/* What nt_freeze_begin records of each step (freeze.c), read by the two writers: nt_freeze_write (freeze.c) and nt_export_c (export.c) */
#pragma once
#include "jit.h"
#include "nt_data.h"

typedef struct { int rank; int64_t shape[NT_MAXDIM]; } fshape;
typedef struct { char *name; int rank; int64_t shape[NT_MAXDIM], numel; nt_node *t; } fparam;
typedef struct {
    jprog *p;
    char **sname;           /* per slot: the parameter's or the input's name */
    unsigned char *named;   /* per slot: 1 an input the step named (nt_name), 0 one it or the library made (a table) */
    int *sparam;            /* per slot: the parameter's index (PARAM) */
    fshape *sshape;         /* per slot: the input's shape */
    void **indata;          /* per slot: the input's data at the last run, if small */
    char **rname;           /* per root: output name, or the assigned parameter's */
    int *rparam;
    fshape *rshape;         /* per root: the output's shape */
    int ninput;
} fprog;
typedef struct { const fprog *p; int n; const fparam *par; int npar; const char *bad; /* why it cannot be written, or null */ } fcapture;
fcapture nwc_freeze_capture(void);
