/* A 2D net that sees a whole scroll cross-section (lib/slicenet.c; examples/slicenet.c trains it): any height x width in steps of
   128, any number of picture channels (a stack of neighbouring slices: 1, 8, 16, 32; the answer is the middle one's, C / 2), one stack a step. The picture's 4 x 4 (or 2 x 2) pixels are folded into channels; levels at 1/4 .. 1/128
   (a pre-activation residual GN U-Net, attention over the whole slice at the last); it writes
     lines  [1][2][H][W]    cos, sin of the phase between sheets (0: a sheet's middle) at full size
     gy gx  [H/4][W/4]      the turn field's steps to the next cell down / right, predicted in the frame (outward, round) of the centre
     u      [H/4][W/4]      the least-squares surface of those steps: turns, up to one constant
     err    [H/4][W/4]      stated error of u, turns;  slip [H/4][W/4]: logit of a miscount by the next turn outwards
   The caller owns the parameters (par, as nt_mega2_par). */
#pragma once
#include "nt.h"

enum { NT_SL_ZERO, NT_SL_ONE, NT_SL_HE, NT_SL_NORMAL };   /* init: a = fan-in (HE) or std (NORMAL) */
enum { NT_SL_MAXL = 8, NT_SL_LAGS = 3 };
typedef nt (*nt_slice_par)(void *ctx, const char *name, int rank, const int64_t *shape, int init, double a);
typedef struct { int fold, levels, w[NT_SL_MAXL], nb[NT_SL_MAXL], att, heads; int64_t mlp; int zw; } nt_slice_cfg;   /* zw > 0: a stack of 4 n slices, n > 1, first goes
   through 3D convs of zw channels on cells of 4 slices, so that sheets that lean from slice to slice are followed; else its slices are plain channels */
typedef struct { nt lines, gy, gx, u, err, slip; } nt_slice_out;
void nt_slice_defaults(nt_slice_cfg *c);   /* fold 4: 96 160 256 384 480 480; SLICE_FOLD=2: 32 at 1/2 before them; 4 attention blocks;
                                             SLICE_WIDTHS=a,b,.. (their count the levels); SLICE_ZW=n: zw (0) */
int nt_slice_step(const nt_slice_cfg *c);  /* H and W are multiples of this */
/* x U8 [1][C][H][W] (0: air or outside), geo real [3]: the centre's y, x in pixels and the hand (+1, -1, 0 unknown) */
void nt_slice_forward(const nt_slice_cfg *c, nt x, nt geo, nt_slice_out *o, nt_slice_par par, void *ctx);
/* the surface u [H][W], mean 0, whose forward differences are nearest to gy, gx [H][W] in least squares (gy's last row, gx's last
   column unread): cosine transforms as matrix products, in f32; differentiable */
nt nt_poisson2(nt gy, nt gx);

/* the truth of one slice. phase U8 [H][W]: codes 0..251 a turn, 252.. unknown; t real [H/4][W/4]: turns; w real [H/4][W/4]:
   weight (0 unknown); i I32 [n]: cells drawn among the known; j I32 [n]: the cell one turn further out, jw real [n]: 1 where there is one;
   lagw real [NT_SL_LAGS]: weights of the slope loss over 2, 8, 24 cells; dz real [1]: turns of error forgiven (labels traced by hand) */
typedef struct { nt phase, t, w, i, j, jw, lagw, dz; } nt_slice_truth;
typedef struct { double phase, pair, slope, conf, slip; } nt_slice_wt;
typedef struct { nt phase, pair, slope, conf, slip, far; } nt_slice_loss;   /* each term, unweighted; far: what the count's gradient was cut by */
void nt_slice_wt_defaults(nt_slice_wt *w);   /* 1 .05 .05 .01 .2 */
/* the scalar to minimise. The pair term's gradient reaches the steps through the Poisson solve many times the slope term's size: it
   is cut to the slope term's norm */
nt nt_slice_losses(const nt_slice_out *o, const nt_slice_truth *t, const nt_slice_wt *w, nt_slice_loss *parts);
