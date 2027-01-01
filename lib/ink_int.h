#pragma once
/* internals of the ink models (lib/ink*.c): the model record, the parameter registry, torch-layout layers, the tile runner */
#include <stdint.h>
#include "nt.h"
#include "nt_ink.h"

typedef struct { nt p; char *name; int state; } ink_regent;
typedef struct { ink_regent *e; int n, cap; int64_t npar; } ink_reg;   /* a model's parameters by state-dict name */
struct ink_model {
    const ink_profile *p;
    int batch;
    int64_t nparams;
    void *cfg;   /* family-specific */
    float *tab;  /* family tables (timesformer rotary sin / cos) */
    const char *ptkey;   /* a torch checkpoint's state-dict entry (set by the family's open; null: the top level, then "state_dict") */
    void *train;         /* the training recipe's state (ink.c's ink_train_adamw) */
    ink_reg reg;         /* its parameters while another model is the current one */
    const char *prec;    /* its steps' NWC_PREC_SET (ink_model_prec) */
    int s16;             /* its steps' nt_store16 (ink_formats) */
    int outs;            /* maps a tile: 0, 1 the probabilities; 2: ink_forward gives [batch][2][tile][tile], the second the family's own (reader5's offset) */
};

typedef struct {
    int (*open)(ink_model *, const char *ckpt);   /* before the build: read the checkpoint's configuration (may be null) */
    nt (*forward)(ink_model *, nt x);
    void (*loaded)(ink_model *);                  /* after the checkpoint (derived tables) */
    int64_t (*infer)(ink_model *, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, float *fwd, float *rev, uint8_t *valid);
    double (*train)(ink_model *, const float *x, const float *y, const float *mask, double lr);   /* one step (may be null) */
    int (*prepare)(ink_model *, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, int64_t y0, int64_t x0, float *out);
} ink_ops;
/* the timesformer / v8in training recipe (ink.c): 0.5 smp Dice + 0.5 soft BCE (smoothing 0.25) on logits(m, x) [B][1][h][w],
   labels nearest-sampled to h x w, gradient norm clipped to 1, AdamW (lr, weight decay as given; lr < 0 in the call: -lr times
   it), BatchNorm (ink_bn) on batch statistics while ink_training */
double ink_train_dice_bce(ink_model *m, nt (*logits)(ink_model *, nt), double lr0, double wd, const float *x, const float *y,
                          const float *mask, double lr);
/* one AdamW step (betas .9 .999, eps 1e-8, weight decay wd; lr as ink_train_step's, lr0 the recipe's) on loss(m, x [B][1]
   [depth][tile][tile], y [B][1][tile][tile], mask (the same, or null), arg), gradient norm clipped to 1; state in m->train */
double ink_train_adamw(ink_model *m, double lr0, double wd, nt (*loss)(ink_model *, nt x, nt y, nt mask, void *), void *arg,
                       const float *x, const float *y, const float *mask, double lr);
int64_t ink_train_steps(const ink_model *m);   /* ink_train_adamw steps so far (the current one included) */
extern int ink_training;
int ink_prepare_clip(const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, int64_t y0, int64_t x0, int64_t z0, int nd,
                     int T, float scale, float *out);
extern const ink_ops ink_timesformer_ops, ink_v8in_ops, ink_ink9um_ops, ink_studio_ops, ink_canonical_ops, ink_hecate_ops, ink_gambiarra_ops, ink_dino3d_ops, ink_reader5_ops, ink_ink2d_ops;
/* Studio's soft-loss training loss on a batch x [B][1][16][128][128], labels [B][128][128] (0 unknown, 1 papyrus, 2 ink) */
nt ink_studio_loss(ink_model *, nt x, nt labels, double smooth, int dropout, uint64_t seed);

/* parameters by state-dict name: the same name gives the same tensor. init > 0: normal with that std, 0: zeros, < 0: the
   constant -init. state: not trainable (running statistics, buffers). */
nt ink_P(int rank, const int64_t *sh, double init, int state, const char *fmt, ...);
nt ink_P1(int64_t n, double init, const char *fmt, ...);
void ink_use(ink_model *);   /* the model whose parameters and formats the steps built from here on take (ink_forward's does it) */
nt ink_find(const char *name);   /* a registered tensor, or null */
void ink_reg_reset(void);
int64_t ink_reg_count(void);
int ink_reg_params(nt *p, const char **names);   /* the trainable tensors (p, names may be null): their count */
int ink_test_nparams(void);
nt ink_test_param(int i);

/* layers in torch's layouts; pre is the module's name ("backbone.layer1.0.conv1") */
nt ink_chanv(nt v, int rank);                                                   /* [C] -> [1][C][1..] */
nt ink_conv(nt x, const char *pre, int64_t co, const int *k, const int *s, const int *p, int bias);   /* Conv2d / Conv3d */
nt ink_linear(nt x, const char *pre, int64_t out, int bias);                   /* Linear: weight [out][in] */
nt ink_bn(nt x, const char *pre, double eps);                                  /* BatchNorm (eval: running statistics) */
nt ink_ln(nt x, const char *pre, double eps);                                  /* LayerNorm over the last axis */
nt ink_gn(nt x, const char *pre, int groups, double eps);                      /* GroupNorm */
extern _Thread_local int ink_gn_once;                                          /* 1: ink_gn as a net that only reads can have it (lib/ink.c) */
nt ink_sl(nt x, int axis, int64_t lo, int64_t hi);
nt ink_cat2(nt a, nt b, int axis);
nt ink_rs(nt x, int rank, ...);                                                /* reshape, dims as int64_t varargs */

/* the ink_9um lane's net (lib/ink_ink9um.c): logits [B][1][T][T] of x [B][1][depth][T][T], ns stages, parameters under pre */
nt ink_stem2d(nt x, const char *pre, int stem, int ns, const int *feat, const int *blocks, const int *stride, const int *dconv);

/* host helpers of the SDK pipelines */
/* of the n values of a 256-bin histogram: the 1st / 99th percentile, the median and the MAD of the values clipped to them */
void ink_robust_stats(const int64_t *h, int64_t n, float *lo, float *hi, float *med, float *mad);
/* tiles 0 .. n - 1 through the net, the host's work beside it: prep(arg, i, x) writes tile i's input [depth][tile][tile] (on
   several threads at once), blend(arg, i, y) takes its map [tile][tile] (one tile at a time, in the order of i, so the sums are
   the one-thread loop's to the bit). The steps are launched one behind the other (nt_step_end_async). INK_SYNC=1: one at a time */
void ink_add_sums(const float *num, const float *den, int64_t n);   /* (ink_set_sums) */
void ink_run_piped(ink_model *, int64_t n, void (*prep)(void *arg, int64_t i, float *x), void (*blend)(void *arg, int64_t i, const float *y),
                   void *arg);
int ink_grid(int64_t len, int tile, int stride, int64_t *pos);   /* the SDK's grid(): range(0, len - tile + 1, stride) + len - tile */
void ink_stats_reset(void);
void ink_stats_add(double step_s, int64_t tiles);
