/* Multi-node training (src/mnode.c, docs/multinode.md): workers on several machines train one net through a coordinator
   (`nwc coord host:port`), with nodes joining and leaving at any time.

   A training loop:
       nt_net_cfg c;
       nt_net_defaults(&c);                       // from NWC_NET, NWC_NET_MODE, ... (README)
       c.steps = 1000, c.batch = B;
       nt_net *n = nt_net_start(&c, np, params, &opt);   // after nt_opt_init; joins, maybe loads state
       while (nt_net_more(n)) {
           for (i < B) sample i is dataset item nt_net_sample(n, i);
           nt_step_begin(); ... nt_grad, nt_opt_step, nt_out(loss, &l) ...; nt_step_end();
           nt_net_end_step(n, l);
       }
       nt_net_stop(n);
   Without NWC_NET (c.coord null) it runs alone: the same data order, checkpoints and resume. */
#pragma once
#include "nt.h"

enum { NT_NET_SYNC, NT_NET_DILOCO };
typedef struct {
    const char *coord;      /* NWC_NET: host:port of the coordinator; null: alone */
    int mode;               /* NWC_NET_MODE: sync (data parallel, every step) or diloco */
    int64_t steps;          /* the run's length in steps (DiLoCo: inner steps, H a round) */
    int64_t batch;          /* samples a step on this node: its weight in the averages */
    int H;                  /* NWC_DILOCO_H: inner steps a round (50) */
    double outer_lr, outer_mom;   /* NWC_DILOCO_LR (0.7), NWC_DILOCO_MOM (0.9): the outer Nesterov SGD */
    int frags;              /* NWC_DILOCO_FRAGS: streaming DiLoCo, the parameters synced in this many staggered fragments (1) */
    int overlap;            /* NWC_DILOCO_OVERLAP: inner steps a fragment's sync may take, hidden behind them (0) */
    int adapt;              /* NWC_DILOCO_ADAPT (1): a round closes when the first node has done its H steps; the others
                               stop after their current one (each node's share scales with its speed) */
    const char *codec;      /* NWC_NET_CODEC: f32, bf16 (default), fp8 */
    int ef;                 /* NWC_NET_EF (1): error feedback of the compression */
    const char *ckpt_dir;   /* NWC_CKPT_DIR: checkpoints, resumed from automatically (null: none) */
    int ckpt_every;         /* NWC_CKPT_EVERY: rounds between checkpoints (sync: steps; 100) */
    uint64_t seed;          /* NWC_NET_SEED: data order */
    int64_t dataset;        /* samples in the dataset: each epoch a permutation of it (0: indices unbounded) */
    int slots;              /* NWC_NET_SLOTS: data lease slots, at least the number of nodes (16) */
    int verbose;            /* NWC_NET_VERBOSE: a line a round */
} nt_net_cfg;
typedef struct nt_net nt_net;

void nt_net_defaults(nt_net_cfg *);
nt_net *nt_net_start(const nt_net_cfg *, int n, const nt *params, nt_opt *opt);
int nt_net_more(nt_net *);                           /* the run has steps left */
int64_t nt_net_step(const nt_net *);                 /* this step's index in the run */
int64_t nt_net_sample(const nt_net *, int64_t i);    /* the dataset item of this step's i-th sample on this node */
void nt_net_end_step(nt_net *, double loss);         /* after nt_step_end: syncs, checkpoints, serves joiners */
double nt_net_loss(const nt_net *);                  /* the nodes' mean loss of the last round (NaN: none yet) */
int nt_net_slot(const nt_net *);                     /* this node's slot (0 alone) */
int64_t nt_net_samples(const nt_net *);              /* samples this node has trained on */
void nt_net_stop(nt_net *);                          /* final checkpoint, leave the group */
