"""morph.py SEGROOT K CHART CTDIR OUT.mp4 [DEC] [FRAMES]: a fold -> flat morph of one sheet: the mesh (every DEC-th vertex,
coloured by the surface CT: CTDIR/vol.u8 central layer from surfrender --res 4) moves from its 3D shape to its chart laid flat
(the chart rigidly placed onto the mesh by 3D Procrustes, so the motion is pure unbending). Frames: matplotlib, ffmpeg H.264."""
import sys, os, subprocess, numpy as np, tifffile, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
seg, k, chart, ctd, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
D = int(sys.argv[6]) if len(sys.argv) > 6 else 8; NF = int(sys.argv[7]) if len(sys.argv) > 7 else 72
s = f"{k:06d}"
X = np.stack([tifffile.imread(f"{seg}/{s}/{c}.tif").astype(np.float64) for c in "xyz"], -1); H, W = X.shape[:2]
U = np.fromfile(chart, np.float32).reshape(2, H, W).transpose(1, 2, 0).astype(np.float64)
ct = np.fromfile(f"{ctd}/vol.u8", np.uint8); L = ct.size // (H * W); ct = ct.reshape(L, H, W)[L // 2].astype(np.float64)
Xd, Ud, Cd = X[::D, ::D], U[::D, ::D], ct[::D, ::D]
ok = (Xd >= 0).all(-1) & (Ud >= 0).all(-1)
h, w = ok.shape
P3 = Xd[ok]; P2 = np.concatenate([Ud[ok], np.zeros((ok.sum(), 1))], 1)
# rigid 3D placement of the flat chart onto the mesh (Kabsch, proper rotation)
a, b = P2 - P2.mean(0), P3 - P3.mean(0)
Uu, _, Vt = np.linalg.svd(a.T @ b); R = Uu @ Vt
if np.linalg.det(R) < 0: Uu[:, -1] *= -1; R = Uu @ Vt
F3 = a @ R + P3.mean(0)
idx = -np.ones((h, w), int); idx[ok] = np.arange(ok.sum())
q = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4); q = q[(q >= 0).all(1)]
col = Cd[ok]; lo, hi = np.percentile(col, [1, 99]); col = np.clip((col - lo) / (hi - lo), 0, 1)
fc = plt.cm.gray(col[q].mean(1))
c0 = P3.mean(0); span = np.ptp(np.concatenate([P3, F3]), 0).max() / 2
fd = out + ".frames"; os.makedirs(fd, exist_ok=True)
for f in range(NF):
    t = 0.5 - 0.5 * np.cos(np.pi * min(1.0, f / (NF * 0.75)))   # ease in/out, then hold flat
    P = (1 - t) * P3 + t * F3
    fig = plt.figure(figsize=(8, 8)); ax = fig.add_subplot(111, projection="3d")
    ax.add_collection3d(Poly3DCollection(P[q], facecolors=fc, edgecolors="none"))
    for d, sfn in enumerate((ax.set_xlim, ax.set_ylim, ax.set_zlim)): sfn(c0[d] - span, c0[d] + span)
    ax.view_init(elev=25, azim=-60 + 40 * f / NF); ax.set_axis_off()
    ax.set_title(f"PHerc1756p sheet {k}: unbending {t:.0%}", fontsize=10)
    fig.savefig(f"{fd}/{f:04d}.png", dpi=90); plt.close(fig)
    print(f, flush=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "18", "-i", f"{fd}/%04d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "4", out], check=True)
print("wrote", out)
