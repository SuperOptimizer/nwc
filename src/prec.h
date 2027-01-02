#pragma once
/* prec.c's pieces, shared with the joint search (joint.c): the sites, a choice applied to the graph, and the trials (calibration,
   timing, the training A/B against f32) exactly as NWC_PREC=search runs them. */
#include "jit.h"

enum { S_ACT, S_GRAD, S_SACT, S_SGRAD, S_W };   /* stored activation / gradient, staged ones, weight operand */
typedef struct {
    int kind;
    nt_node *t;       /* the OP_QUANT (the conv for a weight); null: not in the graph the sites were taken from */
    double err[4];    /* relative RMS error at f b 8 4 */
    double alt[8];    /* estimates (prec.c mx_est): fp8 / mx4 x the ceil scale, the better of ceil and ceil - 1, a 32-channel
                         Hadamard rotation, both */
    char p;           /* the cheapest format within the budget */
} psite;

/* the step's sites by id (a[4]); roots given: the copies those roots reach (a rewritten graph's), else the last made */
int nwc_psites(int nr, nt_node *const *roots, psite **out);
char *nwc_prec_ref(const psite *S, int ns);   /* the all-f32 choice (weights NWC_W_DEF), malloc'd */
/* the graph as the choice has it, roots rewritten in place; undo: null, or a log for nwc_prec_undo */
void nwc_prec_apply(const char *as, int nr, nt_node **roots, void *undo);
void *nwc_prec_log(void);   /* an empty undo log */
/* prec.c's candidate choices from the pruned sites (cand[c] malloc'd) */
enum { NWC_PREC_NC = 8 };
void nwc_prec_cands(const psite *S, int ns, const char *head, char *cand[NWC_PREC_NC]);   /* (head: sites kept f32, or nullptr) */

/* a trial: the step's outputs first, then its assignments; the parameters saved, restored after every run */
typedef struct ptrial ptrial;
ptrial *nwc_ptrial_new(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets);
void nwc_ptrial_free(ptrial *);
void nwc_ptrial_order(const ptrial *, nt_node *const *roots, nt_node **out);   /* step-order roots (any graph's) in the trial's order */
/* calibration: the all-f32 graph rr (trial order) runs once with the sites' samples; each site's errors and pruned format */
int nwc_prec_calibrate(ptrial *, nt_node *const *rr, psite *S, int ns, double gb[2]);   /* (0: its program does not fit: gb, what it needs and what there is) */
jprog *nwc_ptrial_build(ptrial *, nt_node *const *rr, const char *as, int sched);
double nwc_ptrial_time(ptrial *, jprog *, nt_node *const *rr, const char *as);
/* the f32 reference (rr, ref, its program p): its K-step outputs twice, the steps compared and the tolerance (prec.c's) */
void nwc_ptrial_reference(ptrial *, jprog *, nt_node *const *rr, const char *ref);
double nwc_ptrial_dev(ptrial *, jprog *, nt_node *const *rr, const char *as);   /* a candidate's A/B deviation */
size_t nwc_ptrial_ref_size(const ptrial *);   /* the reference's outputs (floats): another graph's f32 step is its own reference */
void nwc_ptrial_ref_get(const ptrial *, float *dst);
void nwc_ptrial_ref_set(ptrial *, const float *src);
void nwc_ptrial_ref_rerun(ptrial *, jprog *, nt_node *const *rr, const char *ref);   /* (the self-agreement and limit kept) */
double nwc_ptrial_lim(const ptrial *);   /* the deviation a candidate may have */
void nwc_ptrial_kinds(const ptrial *, const int **kinds, nt_node *const **targets);   /* in the trial's order */
double nwc_ptrial_d0(const ptrial *, int *ka, int *ks);   /* f32 against itself: deviation, steps compared, steps */
const float *nwc_ptrial_losses(const ptrial *, int ref, int *ks);   /* the last runs' first outputs (null: not a scalar) */
/* the step's graph (cheap; prec.c's memo key) */
uint64_t nwc_prec_fingerprint(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, const char *knobs);
double nwc_prec_now(void);
