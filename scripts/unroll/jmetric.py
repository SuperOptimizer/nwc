"""jmetric.py CORRDIR DEC SEGROOT NAME=PATTERN ... : cross-sheet consistency of per-sheet charts.

PATTERN has {k} for the 6-digit sheet number, e.g. slim=/data/inkqual/charts/{k}/slim.uv.f32. For each pair k, k+1 with
correspondences CORRDIR/corr_{k}_d{DEC}.npz (jflat.py), the chart offset r(p) = UV_{k+1}(q) - R UV_k(p) - t after the best
rigid fit (R, t) per pair; reports per pair and overall:
  rig    RMS of r (voxels): how far the pair is from a single rigid alignment
  mid    RMS of r band-passed (Gaussian 32 minus Gaussian 256 voxels): mid-scale disagreement no smooth slip explains (point noise filtered)
  grad   median / p95 of |dr| / |dUV_k| between grid neighbours (dimensionless relative shear between the two charts)
"""
import sys, numpy as np, tifffile
from scipy.ndimage import gaussian_filter
cd, D, seg = sys.argv[1], int(sys.argv[2]), sys.argv[3]
charts = dict(x.split("=", 1) for x in sys.argv[4:])
import glob, re
ks = sorted(int(re.search(r"corr_(\d+)_d", f).group(1)) for f in glob.glob(f"{cd}/corr_*_d{D}.npz"))
shape = {}
def sh(k):
    if k not in shape: shape[k] = tifffile.imread(f"{seg}/{k:06d}/x.tif").shape
    return shape[k]
def bil(U, r, c):
    h, w = U.shape[1:]
    r0 = np.clip(np.floor(r).astype(int), 0, h - 2); c0 = np.clip(np.floor(c).astype(int), 0, w - 2); fr = r - r0; fc = c - c0
    v = [U[:, r0, c0], U[:, r0, c0 + 1], U[:, r0 + 1, c0], U[:, r0 + 1, c0 + 1]]
    ok = np.all([x[0] >= 0 for x in v], 0)
    return (v[0] * (1 - fr) * (1 - fc) + v[1] * (1 - fr) * fc + v[2] * fr * (1 - fc) + v[3] * fr * fc).T, ok
print("chart\tpair\tn\trig_rms\tmid_rms\tgrad_p50\tgrad_p95")
tot = {n: [] for n in charts}
for k in ks:
    z = np.load(f"{cd}/corr_{k:06d}_d{D}.npz"); fr, fc, good = z["fr"], z["fc"], z["good"]
    H, W = sh(k); Hn, Wn = sh(k + 1)
    okk = tifffile.imread(f"{seg}/{k:06d}/x.tif")[::D, ::D] >= 0
    rr, cc = np.nonzero(okk)
    for n, pat in charts.items():
        try:
            A = np.fromfile(pat.format(k=f"{k:06d}"), np.float32).reshape(2, H, W).astype(np.float64)
            B = np.fromfile(pat.format(k=f"{k + 1:06d}"), np.float32).reshape(2, Hn, Wn).astype(np.float64)
        except FileNotFoundError:
            continue
        P = A[:, rr * D, cc * D].T; okp = (P >= 0).all(1)
        Q, okq = bil(B, fr, fc)
        m = good & okp & okq
        Pm, Qm = P[m], Q[m]
        # best rigid (allow mirror: independently made charts may differ in handedness)
        best = None
        for mir in (1, -1):
            Pp = Pm * [mir, 1]
            pm, qm = Pp.mean(0), Qm.mean(0)
            U_, _, Vt = np.linalg.svd((Pp - pm).T @ (Qm - qm)); R = U_ @ Vt
            if np.linalg.det(R) < 0: U_[:, 1] *= -1; R = U_ @ Vt
            r = Qm - ((Pp - pm) @ R + qm)
            e = np.sqrt((r ** 2).sum(1).mean())
            if best is None or e < best[0]: best = (e, r, mir, R, pm, qm)
        e, r, mir, R, pm, qm = best
        # r on k's decimated grid
        h, w = okk.shape
        Rg = np.full((2, h, w), np.nan); Rg[:, rr[m], cc[m]] = r.T
        Pg = np.full((2, h, w), np.nan); Pg[:, rr[m], cc[m]] = ((Pm * [mir, 1]) @ R).T
        msk = np.isfinite(Rg[0])
        def gs(sig_vox):
            sig = sig_vox / (4.0 * D)
            return np.stack([gaussian_filter(np.where(msk, Rg[i], 0), sig) for i in range(2)]) / np.maximum(gaussian_filter(msk.astype(float), sig), 1e-6)
        band = gs(32.0) - gs(256.0)
        hp = np.sqrt((band ** 2).sum(0)[msk].mean())
        g = []
        for ax in (1, 2):
            dR = np.diff(Rg, axis=ax); dP = np.diff(Pg, axis=ax)
            l = np.sqrt((dR ** 2).sum(0)) / np.maximum(np.sqrt((dP ** 2).sum(0)), 1e-6)
            g.append(l[np.isfinite(l)])
        g = np.concatenate(g)
        print(f"{n}\t{k}-{k + 1}\t{m.sum()}\t{e:.2f}\t{hp:.2f}\t{np.median(g):.4f}\t{np.percentile(g, 95):.4f}", flush=True)
        tot[n].append((e, hp, np.median(g), np.percentile(g, 95)))
for n, v in tot.items():
    if v:
        v = np.array(v); print(f"{n}\tALL\t{len(v)}\t{np.median(v[:, 0]):.2f}\t{np.median(v[:, 1]):.2f}\t{np.median(v[:, 2]):.4f}\t{np.median(v[:, 3]):.4f}")
