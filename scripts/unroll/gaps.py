"""gaps.py STACK: for every sheet pixel of a volwarp stack, the distance along its normal to the next sheet (gapf) and along
-normal to the previous one (gapb), by ray-plane iteration on the neighbour's points; NaN where the ray finds no sheet.
Writes STACK/gapf.f32, STACK/gapb.f32 ([K][H][W]) and prints per-sheet medians."""
import sys, numpy as np
from scipy.spatial import cKDTree
st = sys.argv[1]
K, H, W, STEP = map(int, open(f"{st}/stack.txt").read().split())
pos = np.fromfile(f"{st}/pos.f32", np.float32).reshape(K, H * W, 3); nrm = np.fromfile(f"{st}/nrm.f32", np.float32).reshape(K, H * W, 3)
gf = np.full((K, H * W), np.nan, np.float32); gb = np.full((K, H * W), np.nan, np.float32)
def cast(k, j, sgn):
    ok = np.isfinite(pos[k, :, 0]); okj = np.isfinite(pos[j, :, 0])
    if not ok.any() or not okj.any(): return
    p = pos[k, ok].astype(np.float64); n = sgn * nrm[k, ok].astype(np.float64)
    Q = pos[j, okj].astype(np.float64); NQ = nrm[j, okj].astype(np.float64); tree = cKDTree(Q)
    t = np.full(len(p), 12.0)
    for _ in range(5):
        _, ii = tree.query(p + t[:, None] * n, workers=8)
        q0, nq = Q[ii], NQ[ii]; den = (n * nq).sum(1)
        t = np.where(np.abs(den) > 0.3, ((q0 - p) * nq).sum(1) / np.where(np.abs(den) > 0.3, den, 1), np.nan); t = np.nan_to_num(t, nan=12.0)
    x = p + t[:, None] * n; _, ii = tree.query(x, workers=8); q0 = Q[ii]
    good = (t > 0.5) & (t < 60) & (np.linalg.norm(q0 - x, axis=1) < 1.5 * STEP) & (np.abs(den) > 0.5)
    out = np.where(good, t, np.nan).astype(np.float32)
    (gf if sgn > 0 else gb)[k, ok] = out
for k in range(K):
    if k + 1 < K: cast(k, k + 1, 1)
    if k > 0: cast(k, k - 1, -1)
    print(k + 1, "gapf p50", np.nanmedian(gf[k]) if np.isfinite(gf[k]).any() else None, "hit", np.isfinite(gf[k]).sum(), "gapb p50", np.nanmedian(gb[k]) if np.isfinite(gb[k]).any() else None, flush=True)
gf.tofile(f"{st}/gapf.f32"); gb.tofile(f"{st}/gapb.f32")
