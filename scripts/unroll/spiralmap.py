"""spiralmap.py PHASE.npy PZ0 UMB OUTDIR Z0 Y0 X0 D H W [STEP] [PITCH] [CUTDEG]: the perfect-spiral target of a scroll box from
its winding phase (uw sync: half resolution of the scan level, sheets = level sets, a branch cut where the label steps by 1),
as a coarse map for `volwarp map`.

Each scroll point p gets the target radius R_t = r0 + PITCH (phase(p) + theta'(p) / 2 pi) about the umbilicus (theta' = the
angle from the cut, in [0, 2 pi)): continuous across the cut, an Archimedean spiral for every sheet, constant gap PITCH. The
deformation is radial only (each ray from the umbilicus keeps its angle and height): for an output node (R, theta, z) the
source radius rho on that ray where phase(rho) = (R - r0) / PITCH - hand theta' / 2 pi (the phase along the ray made monotone).
PHASE.npy: int16 x128 slab [nz][H][W] (phslab.py), its first slice at half-res z PZ0; UMB: lines z y x (scan level).
Output box Z0 Y0 X0 D H W (scan-level voxels), nodes every STEP (default 4). aux = 0 within 12 deg of the cut (blended there)
or where the ray had no phase, else 1. Writes OUTDIR/map.txt, OUTDIR/src.f32."""
import sys, os, numpy as np
from scipy.ndimage import map_coordinates
a = sys.argv
P = np.load(a[1]); pz0 = int(a[2]); U = np.array([list(map(float, l.split())) for l in open(a[3])]); out = a[4]
Z0, Y0, X0, D, H, W = map(int, a[5:11]); STEP = int(a[11]) if len(a) > 11 else 4
PITCH = float(a[12]) if len(a) > 12 else 0; CUT = np.radians(float(a[13])) if len(a) > 13 else None
os.makedirs(out, exist_ok=True)
nzp = P.shape[0]
Pf = P.astype(np.float32) / 128; Pf[P == -32768] = np.nan
zs = Z0 + STEP * np.arange((D - 1) // STEP + 1); ys = Y0 + STEP * np.arange((H - 1) // STEP + 1); xs = X0 + STEP * np.arange((W - 1) // STEP + 1)
NT = 2048; FILL = NT * 8 // 360; th = np.linspace(-np.pi, np.pi, NT, endpoint=False); rho = np.arange(0, 2000, 1.0)   # scan-level voxels
src = np.full((len(zs), len(ys), len(xs), 4), np.nan, np.float32)
YY, XX = np.meshgrid(ys, xs, indexing="ij")
for iz, z in enumerate(zs):
    pi = z / 2.0 - pz0
    k = int(np.clip(round(pi), 0, nzp - 1)); sl = Pf[k]
    j = np.searchsorted(U[:, 0], z); j = int(np.clip(j, 1, len(U) - 1)); t = (z - U[j - 1, 0]) / (U[j, 0] - U[j - 1, 0])
    uy, ux = U[j - 1, 1] + t * (U[j, 1] - U[j - 1, 1]), U[j - 1, 2] + t * (U[j, 2] - U[j - 1, 2])
    # phase along rays (half-res sampling, nearest-valid: NaN where off)
    ry = (uy + rho[None] * np.sin(th[:, None])) / 2; rx = (ux + rho[None] * np.cos(th[:, None])) / 2
    v = map_coordinates(np.nan_to_num(sl, nan=-1e4), [ry.ravel(), rx.ravel()], order=1, mode="constant", cval=-1e4).reshape(NT, len(rho))
    v[v < -1e3] = np.nan
    # uw sync leaves a no-data wedge along its own cut (tiles only on their side): fill gaps up to FILL bins along theta
    for c in range(0, len(rho)):
        col = v[:, c]; f = np.isfinite(col)
        if f.sum() < NT // 2 or f.all(): continue
        idx = np.nonzero(f)[0]; ext = np.concatenate([idx - NT, idx, idx + NT]); val = np.tile(col[f], 3)
        miss = np.nonzero(~f)[0]; nb = np.searchsorted(ext, miss)
        gap = ext[nb] - ext[nb - 1]
        ok = gap <= FILL; col[miss[ok]] = np.interp(miss[ok], ext, val)
    if PITCH <= 0:
        g = np.nanmedian(np.diff(v, axis=1)); PITCH = 1.0 / g
        print(f"pitch {PITCH:.2f} voxels (phase gradient {g:.4f} / voxel)", flush=True)
    if CUT is None:   # the cut: where the phase steps up most along +theta
        d = np.diff(v, axis=0, append=v[:1]); jm = np.nanmedian(d, axis=1)
        jm_s = np.convolve(np.nan_to_num(jm), np.ones(31), "same"); CUT = th[int(np.argmax(jm_s))]
        print(f"cut at {np.degrees(CUT):.1f} deg (step over 31 bins {jm_s.max():.2f})", flush=True)
    thp = np.mod(th - CUT, 2 * np.pi)
    if iz == 0:   # the spiral's hand: the phase change once around (the sync puts the turn's step somewhere: summed over all bins)
        d = np.diff(v, axis=0, append=v[:1]); tot = np.nansum(np.nanmedian(d, axis=1))
        HAND = 1.0 if tot >= 0 else -1.0
        print(f"phase change once around {tot:.2f} -> hand {HAND:+.0f}", flush=True)
    S = v + HAND * (thp / (2 * np.pi))[:, None]   # target spiral coordinate along each ray: continuous across the cut
    S = np.fmax.accumulate(np.where(np.isfinite(S), S, -np.inf), axis=1)   # monotone outward
    S[~np.isfinite(S)] = np.nan
    if iz % 10 == 0:   # continuity of the target coordinate around the turn: the worst bin's step
        dS = np.nanmedian(np.diff(S, axis=0, append=S[:1]), axis=1); dS[int(np.argmin(np.abs(np.angle(np.exp(1j * (th - CUT)))))) - 1] -= HAND
        print(f"z {z}: S step between angle bins: p50 {np.nanmedian(np.abs(dS)):.3f} max {np.nanmax(np.abs(dS)):.3f} turns", flush=True)
    if iz == 0:
        s0 = np.nanpercentile(S[:, :40], 50); r0 = -PITCH * s0
        print(f"r0 {r0:.1f} (spiral coordinate {s0:.2f} at the umbilicus)", flush=True)
    # output nodes of this z: R, theta about the same umbilicus (the target is centred on it)
    dy, dx = YY - uy, XX - ux; R = np.hypot(dy, dx); T = np.arctan2(dy, dx)
    it = np.clip(np.round((T + np.pi) / (2 * np.pi) * NT).astype(int) % NT, 0, NT - 1)
    want = (R - r0) / PITCH
    res = np.full(R.shape, np.nan)
    for b in np.unique(it):
        m = it == b; s = S[b]; f = np.isfinite(s)
        if f.sum() < 2: continue
        sv, rv = s[f], rho[f]
        keep = np.concatenate([[True], np.diff(sv) > 0]); sv, rv = sv[keep], rv[keep]
        w = want[m]; r = np.interp(w, sv, rv, left=np.nan, right=np.nan); res[m] = r
    sx = ux + res * np.cos(T); sy = uy + res * np.sin(T)
    ang = np.abs((np.mod(T - CUT + np.pi, 2 * np.pi)) - np.pi)
    aux = np.where(ang < np.radians(12), 0.0, 1.0)
    ok = np.isfinite(res)
    src[iz, ..., 0] = np.where(ok, sx, np.nan); src[iz, ..., 1] = np.where(ok, sy, np.nan); src[iz, ..., 2] = np.where(ok, z, np.nan); src[iz, ..., 3] = np.where(ok, aux, np.nan)
    if iz % 10 == 0: print(f"z {z}: {ok.mean():.2%} of nodes mapped", flush=True)
src.tofile(f"{out}/src.f32")
open(f"{out}/map.txt", "w").write(f"{len(zs)} {len(ys)} {len(xs)} {STEP}\n")
open(f"{out}/spiral.txt", "w").write(f"origin {Z0} {Y0} {X0} step {STEP} pitch {PITCH:.3f} r0 {r0:.2f} cut_deg {np.degrees(CUT):.2f} hand {HAND:+.0f}\n")
print("done", src.shape)
