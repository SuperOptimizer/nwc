/* nt_sample3: a volume resampled through a coarse lattice of source positions (the GPU form of SuperOptimizer/augmentations
   aug_lattice_box: mega2's crop deforms and spatial augmentation). The lattice, [3][nk0][nk1][nk2] f32 (z, y, x source voxel
   coordinates in vol), is interpolated trilinearly with aligned corners to the output box od (output voxel u along axis d at
   lattice coordinate g = u (nk - 1) / (od - 1)); vol, [D][H][W] U8 or F32, is sampled there: NT_S3_LINEAR trilinearly, each
   corner outside the volume taking `fill`; NT_S3_NEAREST at floor(p + 1/2), fill outside. The result [od0][od1][od2] f32 (not
   rounded: a u8 caller rounds). mask, if given: [od] f32, 1 where the nearest source voxel is inside vol, else 0 (the reference's
   array-less NEAREST layer). Forward only (no gradient); every op an ordinary graph node, so it runs on any backend. */
#pragma once
#include "nt.h"

enum { NT_S3_LINEAR = 0, NT_S3_NEAREST = 1 };
nt nt_sample3(nt vol, nt lattice, const int64_t od[3], int mode, double fill, nt *mask);
