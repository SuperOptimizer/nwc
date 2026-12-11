#!/usr/bin/env python3
"""scripts/normflip.py BASE TEST...: where TEST's encoder normals point against BASE's (cos < 0), from two runs' --out dirs
(scripts/sheetcmp.py), by region: the whole cube, the band (BASE's band logit > 0, what sheet discovery clusters), and the surface
(voxels within 1 voxel of BASE's valid decoded points). BASE may be a reference dir (ref_winding.py's, with the same files)."""
import sys, numpy as np
S = 192; V = S ** 3
def load(d):
    n = np.fromfile(f'{d}/enc_normal.f32', np.float32).reshape(3, V).T
    b = np.fromfile(f'{d}/enc_band.f32', np.float32)
    s = np.fromfile(f'{d}/sheets.f32', np.float32).reshape(-1, 45)
    p = np.fromfile(f'{d}/pts_r2.f32', np.float32).reshape(len(s), 49, 49, 3)
    v = np.fromfile(f'{d}/valid_r2.f32', np.float32).reshape(len(s), 49, 49) > 0
    return n, b, p[v]
if len(sys.argv) < 3: sys.exit(__doc__)
base = sys.argv[1]
nb, bb, pb = load(base)
surf = np.zeros((S, S, S), bool)
q = np.rint(pb).astype(int)
for dz in (-1, 0, 1):
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            r = q + (dz, dy, dx)
            r = r[((r >= 0) & (r < S)).all(1)]
            surf[r[:, 0], r[:, 1], r[:, 2]] = True   # pts are zyx voxel coordinates
surf = surf.reshape(V)
band = bb > 0
for t in sys.argv[2:]:
    nt = load(t)[0]
    la, lt = np.linalg.norm(nb, axis=1), np.linalg.norm(nt, axis=1)
    cos = (nb * nt).sum(1) / np.maximum(la * lt, 1e-12)
    out = [f'{t} vs {base}:']
    for name, m in (('cube', np.ones(V, bool)), ('band', band), ('surface', surf)):
        c = cos[m]
        f = c < 0
        out.append(f'{name} {m.sum()} vox: cos min {c.min():.3f}, p0.1 {np.percentile(c, 0.1):.3f}, flipped {f.sum()} ({100 * f.mean():.4f}%), '
                   f'< -0.5 {(c < -0.5).sum()}')
    print('\n  '.join(out))
