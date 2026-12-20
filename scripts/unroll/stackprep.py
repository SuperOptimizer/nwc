"""ZARR=SCAN [SURFRENDER=bin] stackprep.py SEGROOT CHARTPAT K0 K1 OUTDIR [STEP]: a sheet stack for volwarp: each sheet's chart (shared frame) scaled to STEP
voxels a pixel, rasterised by surfrender --uv --geom (point and normal per chart pixel), padded to one grid, normals turned
toward the next sheet; OUTDIR/stack.txt, pos.f32, nrm.f32 ([K][H][W][3], NaN = none)."""
import sys, os, subprocess, shutil, numpy as np, tifffile
seg, pat, k0, k1, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
STEP = int(sys.argv[6]) if len(sys.argv) > 6 else 4
SR = os.environ.get("SURFRENDER", "build/examples/surfrender")   # needs --uv / --geom
ZARR = os.environ["ZARR"]   # the scan (zarr dir)
os.makedirs(out, exist_ok=True); tmp = f"{out}/tmp"; os.makedirs(tmp + "/r", exist_ok=True)
P, N = [], []
for k in range(k0, k1 + 1):
    s = f"{k:06d}"; H0, W0 = tifffile.imread(f"{seg}/{s}/x.tif").shape
    uv = np.fromfile(pat.format(k=s), np.float32).reshape(2, H0, W0)
    sc = np.where(uv >= 0, uv / STEP, -1).astype(np.float32); sc.tofile(f"{tmp}/uv.f32")
    r = subprocess.run([SR, "render", ZARR, f"{seg}/{s}", f"{tmp}/r", "--half", "0", "--uv", f"{tmp}/uv.f32", "--geom", "--threads", "8"], capture_output=True, text=True)
    line = [l for l in r.stdout.splitlines() if l.startswith("surfrender: ")]
    D, h, w = map(int, line[-1].split()[1:4])
    pos = np.fromfile(f"{tmp}/r/pos.f32", np.float32).reshape(h, w, 3); nrm = np.fromfile(f"{tmp}/r/nrm.f32", np.float32).reshape(h, w, 3)
    m = np.fromfile(f"{tmp}/r/mask.u8", np.uint8).reshape(h, w) == 0
    pos[m] = np.nan; nrm[m] = np.nan
    P.append(pos); N.append(nrm); print(s, h, w, int((~m).sum()), flush=True)
shutil.rmtree(tmp)
H = max(p.shape[0] for p in P); W = max(p.shape[1] for p in P); K = len(P)
pos = np.full((K, H, W, 3), np.nan, np.float32); nrm = np.full((K, H, W, 3), np.nan, np.float32)
for i in range(K): pos[i, :P[i].shape[0], :P[i].shape[1]] = P[i]; nrm[i, :N[i].shape[0], :N[i].shape[1]] = N[i]
for i in range(K):   # normals toward the next sheet (the previous for the last)
    j = i + 1 if i + 1 < K else i - 1
    d = pos[j] - pos[i]; dots = np.nansum(d * nrm[i], -1)[np.isfinite(d[..., 0]) & np.isfinite(nrm[i, ..., 0])]
    sgn = np.sign(np.median(dots)) * (1 if j > i else -1)
    if sgn < 0: nrm[i] = -nrm[i]
    print(f"sheet {i + k0}: normal sign {int(sgn)} over {len(dots)} px", flush=True)
pos.tofile(f"{out}/pos.f32"); nrm.tofile(f"{out}/nrm.f32")
open(f"{out}/stack.txt", "w").write(f"{K} {H} {W} {STEP}\n")
print("stack", K, H, W, STEP)
