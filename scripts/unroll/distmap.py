"""distmap.py SEGROOT DEC OUT.png K NAME=PATTERN ...: per-cell log area (and angle) of charts on the dec grid of sheet K."""
import sys, numpy as np, tifffile, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
seg, D, outp, k = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]); ch = [x.split("=", 1) for x in sys.argv[5:]]
s = f"{k:06d}"
X = np.stack([tifffile.imread(f"{seg}/{s}/{c}.tif").astype(np.float64) for c in "xyz"], -1); H, W = X.shape[:2]
Xd = X[::D, ::D]
fig, ax = plt.subplots(2, len(ch), figsize=(5 * len(ch), 10), squeeze=False)
for i, (n, p) in enumerate(ch):
    U = np.fromfile(p.format(k=s), np.float32).reshape(2, H, W)[:, ::D, ::D].transpose(1, 2, 0).astype(np.float64)
    ok = (Xd >= 0).all(-1) & (U >= 0).all(-1)
    a, b, c = Xd[:-1, :-1], Xd[:-1, 1:], Xd[1:, :-1]; ua, ub, uc = U[:-1, :-1], U[:-1, 1:], U[1:, :-1]
    o = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1]
    e1, e2 = b - a, c - a; A3 = np.linalg.norm(np.cross(e1, e2), axis=-1)
    f1, f2 = ub - ua, uc - ua; A2 = np.abs(f1[..., 0] * f2[..., 1] - f1[..., 1] * f2[..., 0])
    la = np.log(np.maximum(A2, 1e-9) / np.maximum(A3, 1e-9)); la[~o] = np.nan
    ax[0, i].imshow(la, vmin=-0.3, vmax=0.3, cmap="RdBu_r"); ax[0, i].set_title(f"{n}: log area (dec {D})")
    ax[1, i].imshow(np.where(o, 1, np.nan) * 0 + 0.5, cmap="gray", vmin=0, vmax=1)
    # chart outline: plot the chart itself (vertices)
    ax[1, i].cla(); pts = U[ok]; ax[1, i].scatter(pts[:, 0], pts[:, 1], s=0.2, c=la[np.clip(np.nonzero(ok)[0], 0, la.shape[0] - 1), np.clip(np.nonzero(ok)[1], 0, la.shape[1] - 1)], cmap="RdBu_r", vmin=-0.3, vmax=0.3)
    ax[1, i].set_aspect("equal"); ax[1, i].invert_yaxis(); ax[1, i].set_title(f"{n}: chart")
fig.savefig(outp, dpi=60)
