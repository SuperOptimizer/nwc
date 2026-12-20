"""diag.py VOLDIR PLANES.f32 DZ M K TAG: flatness diagnostics of a volwarp output: 1:1 xz crops with each sheet's intended
plane drawn, per-sheet residual of where the papyrus lands (box plot + histogram), residual maps over (s, h)."""
import sys, subprocess, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
vd, pf, DZ, M, K, tag = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
import os
VW = os.environ.get("VOLWARP", "build/examples/volwarp")
crops = []
for y in (1500, 2500, 3500):
    subprocess.run([VW, "slice", f"{vd}/ct", "y", str(y), f"{vd}/diag_tmp.pgm"], check=True)
    a = np.array(Image.open(f"{vd}/diag_tmp.pgm"))
    cols = np.nonzero((a > 0).sum(0) > 0.5 * a.shape[0])[0]
    for x0 in (cols[len(cols) // 4], cols[len(cols) // 2]) if len(cols) else ():
        crops.append((y, x0, a[:, x0:x0 + 500]))
fig, ax = plt.subplots(1, len(crops), figsize=(4 * len(crops), 5.5 * a.shape[0] / 500 + 1), squeeze=False)
for i, (y, x0, c) in enumerate(crops):
    ax[0, i].imshow(c, cmap="gray", vmin=0, vmax=255, interpolation="nearest", aspect="equal")
    for k in range(K): ax[0, i].axhline(M + k * DZ, color=plt.cm.tab10(k % 10), lw=0.4, alpha=0.7)
    ax[0, i].set_title(f"y={y} x={x0}..{x0 + 500} (1:1)", fontsize=8); ax[0, i].set_xticks([])
fig.tight_layout(); fig.savefig(f"{vd}/diag_{tag}_crops.png", dpi=150)
R = np.fromfile(pf, np.float32); hs = None
R = R.reshape(K, -1); n = R.shape[1]
import math
fig, ax = plt.subplots(1, 2, figsize=(16, 4))
data = [r[np.isfinite(r)] for r in R]
ax[0].boxplot(data, showfliers=False, whis=(5, 95)); ax[0].axhline(0, color="k", lw=0.5); ax[0].set_xlabel("sheet"); ax[0].set_ylabel("papyrus max - intended plane (vox)")
ax[0].set_title(f"{tag}: per sheet residual (box p25-75, whiskers p5-95); window +-{DZ / 2:.0f}")
allr = np.concatenate(data); ax[1].hist(allr, bins=np.arange(-DZ / 2, DZ / 2 + 0.5, 0.5)); ax[1].set_title(f"all: median {np.median(allr):.2f}, |r| p50 {np.median(np.abs(allr - np.median(allr))):.2f}, p90 {np.percentile(np.abs(allr - np.median(allr)), 90):.2f} vox")
fig.tight_layout(); fig.savefig(f"{vd}/diag_{tag}_hist.png", dpi=90)
print(tag, "median", np.median(allr), "MAD", np.median(np.abs(allr - np.median(allr))), "p90 |dev|", np.percentile(np.abs(allr - np.median(allr)), 90))
open(f"{vd}/diag_{tag}.tsv", "w").write("sheet\tn\tmedian\tmad\n" + "".join(f"{k + 1}\t{len(d)}\t{np.median(d) if len(d) else np.nan:.2f}\t{np.median(np.abs(d - np.median(d))) if len(d) else np.nan:.2f}\n" for k, d in enumerate(data)))
hs, ws = int(sys.argv[7]), int(sys.argv[8]); R3 = R.reshape(K, hs, ws); med = np.median(allr)
fig, ax = plt.subplots(1, 4, figsize=(22, 6))
for i, k in enumerate((8, 22, 40)):
    h = ax[i].imshow(R3[k - 1] - med, vmin=-DZ / 2, vmax=DZ / 2, cmap="RdBu_r"); ax[i].set_title(f"sheet {k}: residual - median (vox), 16-vox grid")
rms = np.sqrt(np.nanmean((R3 - med) ** 2, 0))
h2 = ax[3].imshow(rms, vmin=0, vmax=DZ / 2, cmap="magma"); ax[3].set_title("RMS over sheets (vox)")
fig.colorbar(h, ax=ax[:3], shrink=0.6); fig.colorbar(h2, ax=ax[3], shrink=0.6); fig.savefig(f"{vd}/diag_{tag}_maps.png", dpi=80)
