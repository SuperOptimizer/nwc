"""midmap.py CORRDIR DEC SEGROOT PATTERN K0 K1 OUT.png: per pair, the band-passed (32-256 vox) chart disagreement map |r| and spacing."""
import sys, numpy as np, tifffile, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
cd, D, seg, pat, k0, k1, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
def bil(U, r, c):
    h, w = U.shape[1:]
    bad = ~np.isfinite(r) | ~np.isfinite(c); r = np.nan_to_num(r); c = np.nan_to_num(c)
    r0 = np.clip(np.floor(r).astype(int), 0, h - 2); c0 = np.clip(np.floor(c).astype(int), 0, w - 2); fr = r - r0; fc = c - c0
    v = [U[:, r0, c0], U[:, r0, c0 + 1], U[:, r0 + 1, c0], U[:, r0 + 1, c0 + 1]]
    ok = np.all([x[0] >= 0 for x in v], 0) & ~bad
    return (v[0] * (1 - fr) * (1 - fc) + v[1] * (1 - fr) * fc + v[2] * fr * (1 - fc) + v[3] * fr * fc).T, ok
n = k1 - k0
fig, ax = plt.subplots(2, n, figsize=(5 * n, 10), squeeze=False)
for i, k in enumerate(range(k0, k1)):
    z = np.load(f"{cd}/corr_{k:06d}_d{D}.npz"); fr, fc, good, t = z["fr"], z["fc"], z["good"], z["t"]
    xk = tifffile.imread(f"{seg}/{k:06d}/x.tif"); H, W = xk.shape; Hn, Wn = tifffile.imread(f"{seg}/{k + 1:06d}/x.tif").shape
    okk = xk[::D, ::D] >= 0; rr, cc = np.nonzero(okk)
    A = np.fromfile(pat.format(k=f"{k:06d}"), np.float32).reshape(2, H, W).astype(np.float64)
    B = np.fromfile(pat.format(k=f"{k + 1:06d}"), np.float32).reshape(2, Hn, Wn).astype(np.float64)
    P = A[:, rr * D, cc * D].T; Q, okq = bil(B, fr, fc); m = good & okq & (P >= 0).all(1)
    pm, qm = P[m].mean(0), Q[m].mean(0); U_, _, Vt = np.linalg.svd((P[m] - pm).T @ (Q[m] - qm)); R = U_ @ Vt
    r = Q[m] - ((P[m] - pm) @ R + qm)
    Rg = np.full((2,) + okk.shape, np.nan); Rg[:, rr[m], cc[m]] = r.T; msk = np.isfinite(Rg[0])
    gs = lambda sv: np.stack([gaussian_filter(np.where(msk, Rg[j], 0), sv / (4.0 * D)) for j in range(2)]) / np.maximum(gaussian_filter(msk.astype(float), sv / (4.0 * D)), 1e-6)
    band = np.sqrt(((gs(32.0) - gs(256.0)) ** 2).sum(0)); band[~msk] = np.nan
    sp_ = np.full(okk.shape, np.nan); sp_[rr[good], cc[good]] = t[good]
    h0 = ax[0, i].imshow(band, vmin=0, vmax=15, cmap="magma"); ax[0, i].set_title(f"{k}->{k + 1} mid-band |r| (vox)")
    h1 = ax[1, i].imshow(sp_, vmin=0, vmax=30, cmap="turbo"); ax[1, i].set_title(f"{k}->{k + 1} spacing (vox)")
fig.colorbar(h0, ax=ax[0], shrink=0.7); fig.colorbar(h1, ax=ax[1], shrink=0.7); fig.savefig(outp, dpi=60)
