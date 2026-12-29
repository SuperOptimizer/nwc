#pragma once
/* The ink models of LimeGS/ink-sdk (lib/ink*.c): each of the SDK's adapter families as an nwc net whose parameters carry
   the checkpoint's state-dict names, and the SDK's inference pipeline around it (depth window and order, intensity scaling,
   tiling, blending, the forward / reverse / mean maps). docs/nets.md lists the families and their sources;
   examples/inksdk.c runs a profile on a surface volume and matches it against the SDK's PyTorch output.

   A surface volume is uint8 [D][H][W] (layers, rows, columns) at the profile's scale. Maps are float [H][W] probabilities,
   0 where the profile writes no prediction (no CT under the pixel, no tile). */
#include <stdint.h>
#include "nt.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { INK_TIMESFORMER, INK_V8IN, INK_CANONICAL, INK_HECATE, INK_INK9UM, INK_STUDIO, INK_GAMBIARRA, INK_DINO3D, INK_READER5, INK_INK2D, INK_NFAM } ink_family;
enum { INK_FORWARD = 1, INK_REVERSE = 2, INK_BOTH = 3 };

typedef struct {
    const char *id;         /* the SDK profile id, e.g. "timesformer@gp-scroll1" */
    ink_family fam;
    const char *ckpt;       /* the checkpoint, relative to the models directory (the SDK's `ink-sdk fetch` layout) */
    double um;              /* the scale the profile expects */
    int depth, tile, stride, batch, direction;
    int a, b;               /* family-specific: timesformer depth, heads; hecate 24 / 96 (2.4 / 9.6 um) */
    const int *arch;        /* null: the profile's network; else a family's shrunk variant (tests; lib/ink_<family>.c) */
} ink_profile;

extern const ink_profile ink_profiles[];
extern const int ink_nprofiles;
const ink_profile *ink_profile_find(const char *id);   /* null if unknown */
const char *ink_family_name(ink_family);

/* a model: the profile's net, its parameters named as the checkpoint's state dict. ckpt: a safetensors or torch file (null:
   the initialisation, random); batch: tiles a step (0: the profile's). Its parameters are nwc's
   (ink_model_free is nt_free_all). Several may be open, two of one net with different weights too: each step is built on its own
   model's parameters; free them together, at the end. Null on failure (a message on stderr). */
typedef struct ink_model ink_model;
ink_model *ink_model_open(const ink_profile *, const char *ckpt, int batch);
void ink_model_free(ink_model *);
/* the number formats of the model's steps, as nt_prec_file: null (the default) the environment's */
void ink_model_prec(ink_model *, const char *set);   /* (set: kept, not copied) */
/* a family's own number formats on the GPU, by name: reader5's "16bit", "mixed" (what it opens with: 8 bits where they do not show)
   and "fast" (docs/nets.md, "reader-v5"); null: its default. Studio's "16bit", "mixed", and "auto": mixed for the checkpoint it was judged
   on where the GPU multiplies 8-bit blocks (RTX 50), else 16bit. The ink_9um nets' "16bit" (the maps between
   the layers in bf16; Reader V3's default) and "32bit" (f32; the others'). What was taken, null where the family has no such setting */
const char *ink_formats(ink_model *, const char *prec);
int64_t ink_model_nparams(const ink_model *);
/* every tensor set from its name (the tests' weights, as scripts/inksdk_fixture.py sets the PyTorch model's): value i of
   tensor `name` is ink_synth(name, i) scaled by the tensor's role (below); architecture constants (rotary tables) kept */
void ink_model_synth(ink_model *);
double ink_synth(const char *name, int64_t i);   /* in [0, 1): a hash of the name and the index */
int ink_model_batch(const ink_model *);
/* the net on one batch of prepared tiles x [batch][1][depth][tile][tile] (the profile's normalisation applied): per-pixel
   probabilities [batch][tile][tile] (the sigmoid of the logits, brought to the tile as the SDK does) */
nt ink_forward(ink_model *, nt x);

/* the net on n prepared tiles x [n][depth][tile][tile]: probabilities y [n][tile][tile] (steps of the model's batch, the last
   padded) */
void ink_run_tiles(ink_model *, const float *x, int64_t n, float *y);
double ink_now(void);   /* seconds, monotonic */

/* the SDK pipeline over a surface volume: dir INK_FORWARD / INK_REVERSE / INK_BOTH; fwd / rev [H][W] (either may be null);
   valid [H][W] (or null): where the SDK marks the map valid. Returns the tiles run, -1 on error. */
int64_t ink_infer(ink_model *, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, float *fwd, float *rev, uint8_t *valid);

/* the forward map's sums, for a volume too large for one call: num / den [H][W] (null: off), to which ink_infer adds each window's
   weight times probability, and weight. A strip one window high is one row of the whole volume's windows, so the strips' sums,
   added where they overlap, divide to the whole volume's map (examples/inksurf.c). Families: canonical, hecate, ink9um, dino3d, reader5,
   ink2d (ink_has_sums; 2: the sums are of logits, whose mean's sigmoid is the map); H and W at least a window. */
void ink_set_sums(float *num, float *den);
int ink_has_sums(const ink_profile *);

/* ink2d: every window read n times (1, 2, 4 or 8: as it is, mirrored, upside down, both; then the same with rows and columns
   exchanged), the mean of the logits; -1 for other families or numbers */
int ink_set_views(ink_model *, int n);

/* studio: the volume of the next ink_infer calls holds pieces side by side; u8 [H][W], 0 between them, 1 a piece's pixel, 2 one that
   is wanted (each piece its own windows, whole inside it, those that reach no 2 not run); null: one surface again */
void ink_studio_ask(const uint8_t *ask);

/* reader5: beside the maps, ink_infer's focus offsets: how far, in layers of the order read, the sheet lies past the middle layer;
   fwd / rev [H][W], either may be null (both null: off) */
void ink_set_offsets(float *fwd, float *rev);
/* reader5: which way round its layers are, judged on up to 9 tiles across the volume: score[0] as stored, score[1] reversed (.5
   each where no tile holds enough papyrus); the higher is the side to read, a gap under .12 undecided (its author's limit).
   Returns the tiles read, -1 for other families */
int ink_find_direction(ink_model *, const uint8_t *vol, int64_t D, int64_t H, int64_t W, double score[2]);

/* timing of the last ink_infer: seconds in the steps, on the host around them; tiles, steps */
typedef struct { double step_s, host_s; int64_t tiles, steps; } ink_stats;
ink_stats ink_last_stats(void);
/* on: ink_infer's maps as the floats before the SDK's 8-bit write (hecate, ink9um round or truncate p to uint8 / 255); for
   comparing precisions without the quantisation step. Off by default (the SDK's maps). */
void ink_set_float_maps(int on);
int ink_float_maps(void);

/* training (families with a ported recipe: timesformer, v8in, ink9um, studio): one optimiser step of the family's recipe on x [batch][1]
   [depth][tile][tile] (prepared tiles), labels y [batch][tile][tile] in [0, 1], mask [batch][tile][tile] (1: supervised; null:
   all; timesformer / v8in take none) at learning rate lr (< 0: -lr times the recipe's); returns the loss before the step (NAN
   if the family has no recipe). The optimiser state lives in the model.
   timesformer, v8in (train_timesformer_og.py, the v8-in trainer): 0.5 Dice + 0.5 soft BCE (smoothing 0.25), labels sampled
   nearest to the net's output, gradient norm clipped to 1, AdamW (timesformer lr 3e-5 wd 0.01, v8in lr 2e-5 wd 1e-6),
   BatchNorm on batch statistics; no dropout or augmentation.
   ink9um: the checkpoint config's train.py recipe (lib/ink_ink9um.c). studio: train_softloss.py's soft loss and AdamW (lib/ink_studio.c). */
double ink_train_step(ink_model *, const float *x, const float *y, const float *mask, double lr);
/* distillation (the ink9um nets): one AdamW step (betas .9 .999, weight decay wd, gradient norm clipped to 1) at learning rate
   lr > 0 on prepared tiles x towards soft targets y in [0, 1] (another model's map), each pixel weighted by w (all [batch][..] as
   ink_train_step's): weighted BCE + 0.5 (1 - soft Dice). Returns the loss before the step. Its optimiser state is apart from
   ink_train_step's: use one of the two on a model. */
double ink_distill_step(ink_model *, const float *x, const float *y, const float *w, double lr, double wd);
/* the pipeline's prepared tile at (y0, x0) of a surface volume, direction INK_FORWARD / INK_REVERSE, into out [depth][tile]
   [tile]: 1, 0 if the pipeline skips it (no scan), -1 if the family has no such hook or the volume is too thin */
int ink_prepare_tile(ink_model *, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, int64_t y0, int64_t x0, float *out);

#ifdef __cplusplus
}
#endif
