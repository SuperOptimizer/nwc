/* The effective field of a net: how far from an output the picture still moves it. The caller takes the gradient of one scalar output to
   the picture (nt_grad to an NT_F32 input) and hands it in; the gradient's square and size are gathered by distance, in the plane and
   along z apart, over any number of outputs and pictures. Header only; examples/slicenet.c (`slicenet field`) is a use.
     static nt_field f;  nt_field_add(&f, grad, D, H, W, 1, at);  nt_field_print(&f, "slope", stdout);
   A gradient is what a small change does: a net may lean on far cells for a decision that the gradient at this picture does not show. */
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdio.h>

enum { NT_FIELD_BINS = 16384 };
typedef struct { double sq[2][NT_FIELD_BINS], ab[2][NT_FIELD_BINS]; int n, zero; } nt_field;   /* [0] in the plane, [1] along z; zero: outputs with no gradient */

/* grad [D][H][W]; at [nat][3]: the output's own places z, y, x in voxels (distances are to the nearest) */
static inline void nt_field_add(nt_field *f, const float *grad, int64_t D, int64_t H, int64_t W, int nat, const double (*at)[3])
{
    double t2 = 0, t1 = 0;
    const int64_t n = D * H * W;
    for (int64_t i = 0; i < n; i++) t2 += (double)grad[i] * (double)grad[i], t1 += fabs((double)grad[i]);
    if (!(t2 > 0)) { f->zero++; return; }
    for (int64_t z = 0, i = 0; z < D; z++)
        for (int64_t y = 0; y < H; y++)
            for (int64_t x = 0; x < W; x++, i++) {
                const double g = (double)grad[i];
                if (g == 0) continue;
                double b = 1e30, bz = 0;
                for (int k = 0; k < nat; k++) {
                    const double r = hypot((double)y - at[k][1], (double)x - at[k][2]);
                    if (r < b) b = r, bz = fabs((double)z - at[k][0]);
                }
                const int r[2] = {b < NT_FIELD_BINS ? (int)b : NT_FIELD_BINS - 1, bz < NT_FIELD_BINS ? (int)bz : NT_FIELD_BINS - 1};
                for (int a = 0; a < 2; a++) f->sq[a][r[a]] += g * g / t2, f->ab[a][r[a]] += fabs(g) / t1;
            }
    f->n++;
}
/* the radius that holds the share p of the gradient's square (size = 0) or of its size (1); axis 0: in the plane, 1: along z */
static inline int nt_field_radius(const nt_field *f, int axis, int size, double p)
{
    double c = 0;
    for (int b = 0; b < NT_FIELD_BINS; b++)
        if ((c += (size ? f->ab : f->sq)[axis][b]) >= p * f->n) return b + 1;
    return NT_FIELD_BINS;
}
static inline double nt_field_past(const nt_field *f, int r)   /* the share of the gradient's size farther than r in the plane */
{
    double c = 0;
    for (int b = r; b < NT_FIELD_BINS; b++) c += f->ab[0][b];
    return f->n ? c / f->n : 0;
}
static inline void nt_field_print(const nt_field *f, const char *name, FILE *o)
{
    if (!f->n) { fprintf(o, "  %-28s no gradient (%d outputs)\n", name, f->zero); return; }
    fprintf(o, "  %-28s square 50 / 90 %%: %5d / %5d px | size 50 / 90 %%: %5d / %5d px, past 256: %.2f, past 1024: %.2f | z, size 90 %%: %d", name, nt_field_radius(f, 0, 0, 0.5),
            nt_field_radius(f, 0, 0, 0.9), nt_field_radius(f, 0, 1, 0.5), nt_field_radius(f, 0, 1, 0.9), nt_field_past(f, 256), nt_field_past(f, 1024), nt_field_radius(f, 1, 1, 0.9) - 1);
    if (f->zero) fprintf(o, " (%d outputs without a gradient)", f->zero);
    fputc('\n', o);
}
