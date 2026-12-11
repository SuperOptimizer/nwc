#!/usr/bin/env python3
"""scripts/sheetcmp.py BASE TEST...: the accept check for a low-precision winding inference line (src/prectab.inc): two runs'
sheet discovery compared, each `build/examples/winding infer CKPT --ref DIR --discover 0 --out OUT` (BASE auto, TEST under the
candidate's NWC_PREC_SET; the same NWC_VRAM). Sheets are not matched by anchor: a sheet's anchor is the member nearest its
cluster's centroid, so it slides along the sheet when membership changes slightly, and the decoded 49x49 patch (points 5 voxels
apart) slides with it. Instead, per run the union of every sheet's valid decoded points (pts_r2, valid_r2 logit > 0); both ways
the point-to-surface distance (the offset to the nearest grid point along its normal), counting only points whose nearest
counterpart is interior to its patch (not the outer 2 grid rows): median, p95, the fraction within 1 voxel; and the sheets' count
and phases (in phase order). AGREE: equal counts, max phase diff <= 0.21 (half the clustering's phase tolerance 0.42), p95 <= 0.35
voxel (f32 against auto: 0.287) and >= 99% within 1 voxel. A line also has to save >= 5% kernel time. Needs numpy and scipy."""
import sys, numpy as np
from scipy.spatial import cKDTree
def load(d):
    s = np.fromfile(f'{d}/sheets.f32', np.float32).reshape(-1, 45)
    m = len(s)
    p = np.fromfile(f'{d}/pts_r2.f32', np.float32).reshape(m, 49, 49, 3)
    v = np.fromfile(f'{d}/valid_r2.f32', np.float32).reshape(m, 49, 49) > 0
    inner = np.zeros((49, 49), bool); inner[2:-2, 2:-2] = True
    n = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=2))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    return s, p[v], np.broadcast_to(inner, v.shape)[v], n[v]
def directed(pa, pb, ib, nb):   # point to surface: the offset to the nearest grid point along that point's normal (grid spacing 5 vox)
    _, j = cKDTree(pb).query(pa)
    d = np.abs(((pa - pb[j]) * nb[j]).sum(-1))
    return d[ib[j]]
P95 = 0.35
if len(sys.argv) < 3: sys.exit(__doc__)
base = sys.argv[1]
sa, pa, ia, na = load(base)
for t in sys.argv[2:]:
    sb, pb, ib, nb = load(t)
    d = np.concatenate([directed(pa, pb, ib, nb), directed(pb, pa, ia, na)])
    dphi = np.abs(sa[:, 12] - sb[:, 12]).max() if len(sa) == len(sb) else float('nan')
    print(f'{t:>9} vs {base}: sheets {len(sb)} vs {len(sa)} (max phase diff {dphi:.3f}); valid points {len(pb)} vs {len(pa)}; '
          f'surface distance median {np.median(d):.3f} p95 {np.percentile(d, 95):.3f} vox, within 1 vox {100 * (d < 1).mean():.2f}%: '
          f'{"AGREE" if len(sa) == len(sb) and dphi <= 0.21 and np.percentile(d, 95) <= P95 and (d < 1).mean() >= 0.99 else "DIFFER"}')
