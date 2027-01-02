#pragma once
/* The joint search (NWC_JOINT, joint.c): graph rewrite x per-tensor precision x schedule (fusion, recompute, Winograd, conv
   kernels, layouts) x memory fit, ranked by a cost model calibrated on measured kernel times, the best few timed and checked by
   prec.c's training A/B; cached per graph and device. */
#include "jit.h"

int nwc_joint_on(void);   /* NWC_JOINT=1, or NWC_PREC=search with NWC_GRAPHOPT=search (NWC_JOINT=0: never) */
/* the step's graph as the joint choice has it (searched, or cached); *sched: the schedule its program is lowered under */
nt_node **nwc_joint_roots(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, int *sched);
int nwc_joint_gaveup(void);   /* its f32 programs did not fit the device: off since, NWC_PREC auto instead (graph.c) */
void nwc_joint_reset(void);
const char *nwc_joint_last(int *searches);   /* tests: the last choice's report, the searches run so far */

/* jit.c: the schedule the next new program is lowered under (-1: its own, NWC_SEARCH's) */
extern int nwc_sched_force;
uint64_t nwc_prog_sig(const jprog *);   /* what a lowering is (equal: the same program) */

/* the cost model: a kernel's time is its measured time when one was measured (by the joint search's per-kernel timing, or
   the tuner's), else its roofline time times its class's measured inefficiency, plus a launch; a program's the sum, times the
   measured ratio of whole-program to summed kernel times, plus its memory plan's recompute / offload estimate */
double nwc_cost_prog(const jprog *);
void nwc_kt_note(const jprog *, int k, double t, int tuner);

/* gopt.c, for the joint search: a proposed rewrite (null: none), replayed into roots; saved / loaded with the choice */
void *nwc_gopt_propose(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets);
void nwc_gopt_replay(const void *, int nr, nt_node **roots);
void nwc_gopt_save(const void *, const char *path);
void *nwc_gopt_load(const char *path, int nr);
void nwc_gopt_free(void *);
int nwc_gopt_size(const void *);
