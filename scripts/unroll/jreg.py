"""jreg.py CORRDIR DEC SEGROOT INPAT OUTPAT K0 K1 [--ref K] [--huber H]: per-sheet isometric charts (e.g. qual's) placed in
one stack frame by a rigid motion per sheet (no distortion added): each pair k, k+1's normal-ray correspondences give the
rigid fit of k+1 onto k (robust: Huber IRLS, H voxels), chained outward from the reference sheet. Mirrored charts are
detected and mirrored back. INPAT / OUTPAT have {k} (6-digit). Prints per pair the fit RMS and the mirror flag; writes
OUTPAT charts shifted so the stack's minimum is 2."""
import sys, argparse, numpy as np, tifffile
ap = argparse.ArgumentParser()
for x in ("corr", "dec", "seg", "inpat", "outpat", "k0", "k1"): ap.add_argument(x)
ap.add_argument("--ref", type=int, default=0); ap.add_argument("--huber", type=float, default=5.0)
a = ap.parse_args(); D = int(a.dec); k0, k1 = int(a.k0), int(a.k1); ref = a.ref or (k0 + k1) // 2
def bil(U, r, c):
    h, w = U.shape[1:]
    bad = ~np.isfinite(r) | ~np.isfinite(c); r = np.nan_to_num(r); c = np.nan_to_num(c)
    r0 = np.clip(np.floor(r).astype(int), 0, h - 2); c0 = np.clip(np.floor(c).astype(int), 0, w - 2); fr = r - r0; fc = c - c0
    v = [U[:, r0, c0], U[:, r0, c0 + 1], U[:, r0 + 1, c0], U[:, r0 + 1, c0 + 1]]
    ok = np.all([x[0] >= 0 for x in v], 0) & ~bad
    return (v[0] * (1 - fr) * (1 - fc) + v[1] * (1 - fr) * fc + v[2] * fr * (1 - fc) + v[3] * fr * fc).T, ok
UV = {}
for k in range(k0, k1 + 1):
    H, W = tifffile.imread(f"{a.seg}/{k:06d}/x.tif").shape
    UV[k] = np.fromfile(a.inpat.format(k=f"{k:06d}"), np.float32).reshape(2, H, W).astype(np.float64)
def fit(P, Q):
    """rigid (R, t, mirror of Q) with R Q' + t ~ P, Huber IRLS"""
    best = None
    for mir in (1, -1):
        Qm = Q * [mir, 1]; w = np.ones(len(P))
        for _ in range(8):
            pm = (w[:, None] * P).sum(0) / w.sum(); qm = (w[:, None] * Qm).sum(0) / w.sum()
            U_, _, Vt = np.linalg.svd(((Qm - qm) * w[:, None]).T @ (P - pm)); R = (U_ @ Vt).T
            if np.linalg.det(R) < 0: U_[:, 1] *= -1; R = (U_ @ Vt).T
            r = np.linalg.norm(P - ((Qm - qm) @ R.T + pm), axis=1)
            w = np.where(r < a.huber, 1.0, a.huber / np.maximum(r, 1e-9))
        e = np.sqrt(np.median(r ** 2))
        if best is None or e < best[0]: best = (e, mir, R, pm - qm @ R.T, np.sqrt((r ** 2).mean()))
    return best
# transforms T[k]: x -> R (x * [mir,1]) + t into the frame of ref
T = {ref: (1, np.eye(2), np.zeros(2))}
def apply(k, x):
    mir, R, t = T[k]; return (x * [mir, 1]) @ R.T + t
order = [(k, k + 1, +1) for k in range(ref, k1)] + [(k + 1, k, -1) for k in range(ref - 1, k0 - 1, -1)]
for kf, kn, d in order:   # kf has a transform, kn gets one
    kk = min(kf, kn)
    z = np.load(f"{a.corr}/corr_{kk:06d}_d{D}.npz"); fr, fc, good = z["fr"], z["fc"], z["good"]
    okk = tifffile.imread(f"{a.seg}/{kk:06d}/x.tif")[::D, ::D] >= 0; rr, cc = np.nonzero(okk)
    A = UV[kk]; P = A[:, rr * D, cc * D].T; Q, okq = bil(UV[kk + 1], fr, fc)
    m = good & okq & (P >= 0).all(1)
    if kf == kk:   # known k, new k+1: map Q (k+1 chart) to P in k's frame
        Pf = apply(kf, P[m]); e, mir, R, t, rms = fit(Pf, Q[m]); T[kn] = (mir, R, t)
    else:          # known k+1, new k: map P (k chart) onto Q in k+1's frame
        Qf = apply(kf, Q[m]); e, mir, R, t, rms = fit(Qf, P[m]); T[kn] = (mir, R, t)
    print(f"{kk}-{kk + 1}\tn {m.sum()}\tmedian-rms {e:.2f}\trms {rms:.2f}\tmirror {mir}\trot {np.degrees(np.arctan2(R[1, 0], R[0, 0])):.1f}", flush=True)
out = {}; lo = np.array([np.inf, np.inf])
for k in range(k0, k1 + 1):
    U = UV[k]; ok = (U >= 0).all(0); X = apply(k, U[:, ok].T); out[k] = (ok, X); lo = np.minimum(lo, X.min(0))
for k in range(k0, k1 + 1):
    ok, X = out[k]; U = -np.ones_like(UV[k]); X = X - lo + 2; U[0][ok] = X[:, 0]; U[1][ok] = X[:, 1]
    U.astype(np.float32).tofile(a.outpat.format(k=f"{k:06d}"))
print("frame size", (np.max([out[k][1].max(0) for k in out], 0) - lo + 4).round())
