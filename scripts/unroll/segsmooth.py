"""segsmooth.py SEGROOT OUTROOT SIGMA_VOX K0 K1: tifxyz meshes low-passed (normalised Gaussian over the grid, holes kept)."""
import sys, os, shutil, numpy as np, tifffile
from scipy.ndimage import gaussian_filter
seg, out, sv, k0, k1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
sig = sv / 4.0
for k in range(k0, k1 + 1):
    s = f"{k:06d}"; os.makedirs(f"{out}/{s}", exist_ok=True)
    X = np.stack([tifffile.imread(f"{seg}/{s}/{c}.tif").astype(np.float64) for c in "xyz"], 0)
    ok = (X >= 0).all(0); w = gaussian_filter(ok.astype(float), sig)
    for i, c in enumerate("xyz"):
        Y = gaussian_filter(np.where(ok, X[i], 0), sig) / np.maximum(w, 1e-9)
        Y[~ok] = -1
        tifffile.imwrite(f"{out}/{s}/{c}.tif", Y.astype(np.float32), compression="zlib")
    shutil.copy(f"{seg}/{s}/meta.json", f"{out}/{s}/meta.json")
    print(s, flush=True)
