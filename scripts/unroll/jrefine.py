"""jrefine.py SEGROOT K INUV OUTUV [--iters N] [--beta B] [--agg A] [--dec D]: full-resolution ARAP of one tifxyz sheet,
started from a coarse chart (INUV, float32 [2][h][w], e.g. jflat.py's joint.uv.f32) and anchored to it only at low
frequency: each A x A voxel cell's mean chart position stays near the coarse chart's (weight B per vertex), so the joint
layout across sheets is kept while the fine detail becomes isometric to this sheet's own mesh. Triangles with an edge
over 3x the median are cut (cracks open). Writes OUTUV (same format, -1 = none) and prints the distortion."""
import sys, time, argparse, numpy as np, tifffile, scipy.sparse as sp, pypardiso
ap = argparse.ArgumentParser()
ap.add_argument("seg"); ap.add_argument("k", type=int); ap.add_argument("inuv"); ap.add_argument("outuv")
ap.add_argument("--iters", type=int, default=15); ap.add_argument("--beta", type=float, default=1.0)
ap.add_argument("--agg", type=float, default=64.0); ap.add_argument("--dec", type=int, default=1)
ap.add_argument("--cut", type=float, default=3.0)
a = ap.parse_args()
T0 = time.time()
s = f"{a.k:06d}"; D = a.dec
XF = np.stack([tifffile.imread(f"{a.seg}/{s}/{c}.tif").astype(np.float64) for c in "xyz"], -1)
H, W = XF.shape[:2]
C0 = np.fromfile(a.inuv, np.float32).reshape(2, H, W).astype(np.float64)
X = XF[::D, ::D]; Ci = C0[:, ::D, ::D]
ok = (X >= 0).all(-1) & (Ci >= 0).all(0)
h, w = ok.shape
idx = -np.ones((h, w), np.int64); idx[ok] = np.arange(ok.sum()); V = X[ok]; NV = len(V)
rr, cc = np.nonzero(ok)
tl, tr, bl, br = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
f1 = np.stack([tl, bl, tr], -1).reshape(-1, 3); f2 = np.stack([tr, bl, br], -1).reshape(-1, 3)
F = np.concatenate([f1[(f1 >= 0).all(1)], f2[(f2 >= 0).all(1)]])
el = np.stack([np.linalg.norm(V[F[:, i]] - V[F[:, (i + 1) % 3]], axis=1) for i in range(3)], 1)
med = np.median(el[:, [0, 2]])
keep = (el[:, 0] < a.cut * med) & (el[:, 2] < a.cut * med) & (el[:, 1] < a.cut * med * 1.5) & (el.min(1) > 0.05 * med)
F = F[keep]; NT = len(F)
A_, B_, C_ = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
e1, e2 = B_ - A_, C_ - A_
x = e1 / np.linalg.norm(e1, axis=1, keepdims=True); n = np.cross(e1, e2); Ar = 0.5 * np.linalg.norm(n, axis=1)
n /= (2 * Ar)[:, None]; y = np.cross(n, x)
E = np.stack([np.stack([(e1 * x).sum(1), np.zeros(NT)], 1), np.stack([(e2 * x).sum(1), (e2 * y).sum(1)], 1)], 1)
Ei = np.linalg.inv(E)
rows, cols, vals = [], [], []
for d in range(2):
    r = np.arange(NT) * 2 + d
    rows += [r, r, r]; cols += [F[:, 0], F[:, 1], F[:, 2]]; vals += [-(Ei[:, d, 0] + Ei[:, d, 1]), Ei[:, d, 0], Ei[:, d, 1]]
G = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * NT, NV))
Wd = sp.diags(np.repeat(Ar, 2))
U0 = np.stack([Ci[0][ok], Ci[1][ok]], 1)
# orientation: mirror for the solve if the start chart is negatively oriented
J = (G @ U0).reshape(NT, 2, 2).transpose(0, 2, 1); flip = np.mean(np.linalg.det(J) < 0) > 0.5
if flip: U0[:, 0] = -U0[:, 0]
# low-frequency anchor: cell means
ag = a.agg / (4.0 * D)
cid = (rr // ag).astype(np.int64) * 100000 + (cc // ag).astype(np.int64)
uc, inv, cnt = np.unique(cid, return_inverse=True, return_counts=True)
Aa = sp.csr_matrix((1.0 / np.sqrt(cnt[inv]), (inv, np.arange(NV))), shape=(len(uc), NV))   # sqrt(n) * mean
vA = (4.0 * D) ** 2
target = Aa @ U0
M = (G.T @ Wd @ G + a.beta * vA * (Aa.T @ Aa) + sp.diags(np.full(NV, 1e-8 * vA))).tocsr()
PS = pypardiso.PyPardisoSolver(); PS.factorize(M)
U = U0.copy()
def stats(U):
    J = (G @ U).reshape(NT, 2, 2).transpose(0, 2, 1)
    sv = np.linalg.svd(J, compute_uv=False); dt = np.linalg.det(J)
    ar = sv[:, 0] * sv[:, 1]; an = sv[:, 0] / np.maximum(sv[:, 1], 1e-12)
    return J, f"area p50 {np.median(ar):.4f} |log area| p95 {np.percentile(np.abs(np.log(np.maximum(ar, 1e-9))), 95):.4f} angle p50 {np.median(an):.4f} p95 {np.percentile(an, 95):.4f} flipped {(dt <= 0).mean():.5f}"
J, st = stats(U); print(f"[{time.time() - T0:.0f}s] sheet {a.k} dec {D}: {NV} verts {NT} tris; start {st}", flush=True)
for it in range(a.iters):
    Uu, sv, Vt = np.linalg.svd(J); R = Uu @ Vt
    neg = np.linalg.det(R) < 0; Uu[neg, :, 1] *= -1; R[neg] = Uu[neg] @ Vt[neg]
    b = G.T @ (Wd @ R.transpose(0, 2, 1).reshape(2 * NT, 2)) + a.beta * vA * (Aa.T @ target) + 1e-8 * vA * U
    U = PS.solve(M, np.ascontiguousarray(b))
    J, st = stats(U)
    if it % 5 == 4 or it == a.iters - 1: print(f"[{time.time() - T0:.0f}s] iter {it}: {st}", flush=True)
if flip: U[:, 0] = -U[:, 0]
out = -np.ones((2, h, w)); out[0][ok] = U[:, 0]; out[1][ok] = U[:, 1]
if D > 1:   # nearest-coarse upsample is enough for testing; production uses dec 1
    out = np.repeat(np.repeat(out, D, 1), D, 2)[:, :H, :W]
    out[:, ~(XF >= 0).all(-1)] = -1
out.astype(np.float32).tofile(a.outuv)
