"""jflat.py: joint thin-shell flattening of a stack of tifxyz sheets (PHerc1756p sandwich).

  jflat.py SEGROOT OUTDIR [--sheets A B] [--dec D] [--iters N] [--lam L] [--mu M] [--cell C] [--threads T]

Every sheet is an elastic shell flattened near-isometrically (ARAP: local best rotations per triangle, global sparse
solve). Neighbouring sheets k, k+1 are coupled through normal-ray correspondences p -> q: the chart offset
UV_{k+1}(q) - UV_k(p) must equal a smooth slip field S_k (bilinear lattice over sheet k's grid, cell C voxels), so the
sheets may slide past one another (inner layers are shorter), but they cannot shear or rotate against one another
locally. Triangles whose 3D edges are much longer than the grid's are cut, so cracks open instead of stretching shut.
All sheets share one chart frame: pixel (i, j) of sheet k and of sheet k+1 are (up to the smooth slip) the same place.

Writes OUTDIR/NNNNNN/joint.uv.f32 (float32 [2][h][w], u then v in voxels = output pixels, -1 none; surfrender --uv),
OUTDIR/corr_NNNNNN.npz (correspondences and spacing), OUTDIR/log.txt.
"""
import sys, os, time, json, argparse
import numpy as np, tifffile
import scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("seg"); ap.add_argument("out")
ap.add_argument("--sheets", nargs=2, type=int, default=[1, 52])
ap.add_argument("--dec", type=int, default=4)         # solve on every dec-th grid row/column (tifxyz step 4 voxels)
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--lam", type=float, default=1.0)     # coupling weight (per correspondence, relative to triangle area)
ap.add_argument("--mu", type=float, default=50.0)     # slip lattice smoothness
ap.add_argument("--cell", type=float, default=256.0)  # slip lattice cell, voxels of sheet k's grid
ap.add_argument("--cut", type=float, default=3.0)     # cut triangles with an edge > cut x the median edge
ap.add_argument("--nocouple", action="store_true")
ap.add_argument("--corrdir", default=None)
ap.add_argument("--sreg", type=float, default=1e-6)
ap.add_argument("--corrseg", default=None)   # mesh root for the correspondences only (e.g. smoothed meshes: no tracer stripes)
ap.add_argument("--tear", type=float, default=0.0)   # >0: fracture: triangles at a boundary strained over this (|log area| or log aniso) are cut
ap.add_argument("--tear-every", type=int, default=5)
ap.add_argument("--tear-until", type=int, default=60)
ap.add_argument("--pcg", action="store_true")   # block-Jacobi (per sheet + its slip lattice, pardiso) preconditioned CG: scales to the whole stack
ap.add_argument("--agg", type=float, default=0.0)   # >0: couple only the per-cell (agg voxels) mean offsets: sheets keep their own fine wrinkles
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
LOG = open(f"{a.out}/log.txt", "a")
T0 = time.time()
def log(*s):
    m = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in s); print(m, flush=True); LOG.write(m + "\n"); LOG.flush()
log("args", vars(a))
STEP = 4.0   # voxels per tifxyz grid step (scale 0.25)
D = a.dec


def load(k, root=None):
    d = f"{root or a.seg}/{k:06d}"
    X = np.stack([tifffile.imread(f"{d}/{c}.tif").astype(np.float64) for c in "xyz"], -1)
    ok = (X >= 0).all(-1)
    return X, ok


def grid_normals(X, ok):
    """unit normals by central differences (cross d/dcol x d/drow), 0 where undefined"""
    Xp = np.where(ok[..., None], X, np.nan)
    dc = np.full_like(Xp, np.nan); dr = np.full_like(Xp, np.nan)
    dc[:, 1:-1] = Xp[:, 2:] - Xp[:, :-2]; dr[1:-1] = Xp[2:] - Xp[:-2]
    # one-sided at borders / holes
    fc = Xp[:, 1:] - Xp[:, :-1]; fr = Xp[1:] - Xp[:-1]
    m = np.isnan(dc[..., 0]); dc[:, :-1][m[:, :-1]] = fc[m[:, :-1]] * 2; m = np.isnan(dc[..., 0]); dc[:, 1:][m[:, 1:]] = fc[m[:, 1:]] * 2
    m = np.isnan(dr[..., 0]); dr[:-1][m[:-1]] = fr[m[:-1]] * 2; m = np.isnan(dr[..., 0]); dr[1:][m[1:]] = fr[m[1:]] * 2
    n = np.cross(dc, dr); l = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.where(l > 0, l, np.nan)
    return np.nan_to_num(n), dc / 2, dr / 2


class Sheet:
    pass


sheets = []
for k in range(a.sheets[0], a.sheets[1] + 1):
    S = Sheet(); S.k = k
    X, ok = load(k)
    S.H, S.W = X.shape[:2]
    S.Xf, S.okf = X, ok
    Xd, okd = X[::D, ::D], ok[::D, ::D]
    S.h, S.w = Xd.shape[:2]
    idx = -np.ones((S.h, S.w), np.int64); idx[okd] = np.arange(okd.sum())
    S.idx, S.V, S.ok = idx, Xd[okd], okd
    rr, cc = np.nonzero(okd); S.rc = np.stack([rr, cc], 1)
    tl, tr, bl, br = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    f1 = np.stack([tl, bl, tr], -1).reshape(-1, 3); f2 = np.stack([tr, bl, br], -1).reshape(-1, 3)
    F = np.concatenate([f1[(f1 >= 0).all(1)], f2[(f2 >= 0).all(1)]])
    V = S.V
    el = np.stack([np.linalg.norm(V[F[:, i]] - V[F[:, (i + 1) % 3]], axis=1) for i in range(3)], 1)
    med = np.median(el[:, [0, 2]])   # the two grid-aligned edges (tl-bl, tr-tl)
    # the diagonal (edge 1) is ~sqrt2 longer
    keep = (el[:, 0] < a.cut * med) & (el[:, 2] < a.cut * med) & (el[:, 1] < a.cut * med * 1.5) & (el.min(1) > 0.05 * med)
    S.F = F[keep]; S.ncut = int((~keep).sum())
    # per-triangle local 2D frames: gradient operator rows
    sheets.append(S)
    log(f"sheet {k}: grid {S.H}x{S.W}, dec {S.h}x{S.w}, {len(S.V)} verts, {len(S.F)} tris, {S.ncut} cut, edge median {med:.2f}")

# global vertex numbering
off = 0
for S in sheets:
    S.off = off; off += len(S.V)
NV = off


def tri_frames(V, F):
    a_, b_, c_ = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = b_ - a_, c_ - a_
    x = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
    n = np.cross(e1, e2); A = 0.5 * np.linalg.norm(n, axis=1); n /= (2 * A)[:, None]
    y = np.cross(n, x)
    P = np.stack([np.zeros((len(F), 2)), np.stack([(e1 * x).sum(1), np.zeros(len(F))], 1), np.stack([(e2 * x).sum(1), (e2 * y).sum(1)], 1)], 1)   # T,3,2
    return P, A


# gradient operator: for triangle t with local 2D coords P (3x2), the Jacobian of u (scalar per vertex) is
# grad = [u1-u0, u2-u0] @ inv([[p1-p0],[p2-p0]])^T ; build G (2T x NV) so that G @ u = per-triangle gradient
rowsG, colsG, valsG, areas, Pinv_all = [], [], [], [], []
tbase = 0
for S in sheets:
    P, A = tri_frames(S.V, S.F)
    E = np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]], 1)   # T,2(edges),2(xy)
    Ei = np.linalg.inv(E)   # T,2,2 : grad = Ei @ [du1, du2]
    T = len(S.F)
    # grad_d = Ei[d,0]*(u1-u0) + Ei[d,1]*(u2-u0)
    vid = S.F + S.off
    for d in range(2):
        r = (tbase + np.arange(T)) * 2 + d
        rowsG += [r, r, r]; colsG += [vid[:, 0], vid[:, 1], vid[:, 2]]
        valsG += [-(Ei[:, d, 0] + Ei[:, d, 1]), Ei[:, d, 0], Ei[:, d, 1]]
    areas.append(A); S.tbase = tbase; S.T = T; tbase += T
NT = tbase
G = sp.csr_matrix((np.concatenate(valsG), (np.concatenate(rowsG), np.concatenate(colsG))), shape=(2 * NT, NV))
Ar = np.concatenate(areas)
Wd = sp.diags(np.repeat(Ar, 2))
log(f"{NV} vertices, {NT} triangles")


# ---------- correspondences between sheet k and k+1 along k's normal ----------
def bilin_idx(S, r, c):
    """decimated-grid bilinear weights at fractional full-res grid position (r, c): 4 vertex ids and weights; ok mask"""
    rd, cd = r / D, c / D
    r0 = np.floor(rd).astype(int); c0 = np.floor(cd).astype(int); fr = rd - r0; fc = cd - c0
    good = (r0 >= 0) & (c0 >= 0) & (r0 + 1 < S.h) & (c0 + 1 < S.w)
    r0 = np.clip(r0, 0, S.h - 2); c0 = np.clip(c0, 0, S.w - 2)
    ids = np.stack([S.idx[r0, c0], S.idx[r0, c0 + 1], S.idx[r0 + 1, c0], S.idx[r0 + 1, c0 + 1]], 1)
    wts = np.stack([(1 - fr) * (1 - fc), (1 - fr) * fc, fr * (1 - fc), fr * fc], 1)
    good &= (ids >= 0).all(1)
    return ids, wts, good


def correspond(S, Sn):
    """for each decimated vertex of S, the hit of its normal ray on Sn: full-res fractional grid (r, c) of Sn, distance"""
    n, _, _ = grid_normals(S.Xf, S.okf)
    nd = n[::D, ::D][S.ok]
    # orient: + toward the next sheet (stack grows in +y)
    if np.median(nd[:, 1]) < 0: nd = -nd
    Pn = Sn.Xf[Sn.okf]; rrn, ccn = np.nonzero(Sn.okf)
    nn, dcn, drn = grid_normals(Sn.Xf, Sn.okf)
    tree = cKDTree(Pn)
    p = S.V
    gap = 12.5
    x = p + gap * nd
    for it in range(4):
        _, j = tree.query(x, workers=8)
        q0 = Pn[j]; nq = nn[rrn[j], ccn[j]]
        den = (nd * nq).sum(1)
        t = ((q0 - p) * nq).sum(1) / np.where(np.abs(den) > 0.3, den, np.nan)
        x = p + np.nan_to_num(t, nan=gap)[:, None] * nd
    # fractional position: x - q0 ~ a*dX/dc + b*dX/dr
    jc = dcn[rrn[j], ccn[j]]; jr = drn[rrn[j], ccn[j]]
    M = np.stack([jc, jr], 2)   # N,3,2
    dx = x - q0
    MtM = np.einsum("nij,nik->njk", M, M); Mtb = np.einsum("nij,ni->nj", M, dx)
    det = MtM[:, 0, 0] * MtM[:, 1, 1] - MtM[:, 0, 1] ** 2
    okd = np.abs(det) > 1e-6
    inv = np.stack([np.stack([MtM[:, 1, 1], -MtM[:, 0, 1]], 1), np.stack([-MtM[:, 1, 0], MtM[:, 0, 0]], 1)], 1) / np.where(okd, det, 1)[:, None, None]
    ab = np.einsum("njk,nk->nj", inv, Mtb)
    fc = ccn[j] + ab[:, 0]; fr = rrn[j] + ab[:, 1]
    resid = np.linalg.norm(dx - np.einsum("nij,nj->ni", M, ab), axis=1)
    good = okd & np.isfinite(t) & (t > 3) & (t < 45) & (np.abs(ab) < 1.5).all(1) & (resid < 2.0) & (np.abs(den) > 0.7)
    return fr, fc, t, good


# ---------- slip lattice per pair ----------
def lattice(S):
    """bilinear lattice over S's full-res grid (cell a.cell voxels): shape, and for each decimated vertex 4 node ids/wts"""
    cs = a.cell / STEP   # grid steps per cell
    lh = int(np.ceil((S.H - 1) / cs)) + 1; lw = int(np.ceil((S.W - 1) / cs)) + 1
    r = S.rc[:, 0] * D / cs; c = S.rc[:, 1] * D / cs
    r0 = np.minimum(np.floor(r).astype(int), lh - 2); c0 = np.minimum(np.floor(c).astype(int), lw - 2)
    fr = r - r0; fc = c - c0
    ids = np.stack([r0 * lw + c0, r0 * lw + c0 + 1, (r0 + 1) * lw + c0, (r0 + 1) * lw + c0 + 1], 1)
    wts = np.stack([(1 - fr) * (1 - fc), (1 - fr) * fc, fr * (1 - fc), fr * fc], 1)
    return lh, lw, ids, wts


Crow, Ccol, Cval, Lrow, Lcol, Lval = [], [], [], [], [], []
ncr = 0; nslip = 0; nlr = 0
pairs = []
if not a.nocouple:
    for S, Sn in zip(sheets[:-1], sheets[1:]):
        cf = f"{a.corrdir or a.out}/corr_{S.k:06d}_d{D}.npz"
        if os.path.exists(cf):
            z = np.load(cf); fr, fc, t, good = z["fr"], z["fc"], z["t"], z["good"]
        else:
            if a.corrseg:
                S2, Sn2 = Sheet(), Sheet()
                for A_, B_ in ((S2, S), (Sn2, Sn)):
                    X_, ok_ = load(B_.k, a.corrseg); A_.Xf, A_.okf = X_, ok_ & B_.okf; A_.ok = B_.ok
                    A_.V = X_[::D, ::D][B_.ok]
                fr, fc, t, good = correspond(S2, Sn2)
            else:
                fr, fc, t, good = correspond(S, Sn)
            np.savez_compressed(cf, fr=fr, fc=fc, t=t, good=good)
        ids, wts, g2 = bilin_idx(Sn, fr, fc)
        good = good & g2
        lh, lw, lid, lwt = lattice(S)
        sbase = NV + nslip; nslip += lh * lw; S.sl = (sbase, sbase + lh * lw)
        pv = np.nonzero(good)[0]
        m = len(pv)
        # residual row: sum_w UV_{k+1}[ids] - UV_k[p] - sum lwt S[lid]
        if a.agg > 0:
            ag = a.agg / STEP / D   # decimated steps per aggregation cell
            cid = (S.rc[pv, 0] // ag).astype(np.int64) * 100000 + (S.rc[pv, 1] // ag).astype(np.int64)
            uc, inv, cnt = np.unique(cid, return_inverse=True, return_counts=True)
            r = ncr + inv; sc = 1.0 / np.sqrt(cnt[inv]); nrows = len(uc)
        else:
            r = ncr + np.arange(m); sc = np.ones(m); nrows = m
        Crow += [np.repeat(r, 4), r, np.repeat(r, 4)]
        Ccol += [(ids[pv] + Sn.off).ravel(), pv + S.off, (lid[pv] + sbase).ravel()]
        Cval += [(wts[pv] * sc[:, None]).ravel(), -sc, -(lwt[pv] * sc[:, None]).ravel()]
        ncr += nrows
        # lattice smoothness: second differences along rows and columns (penalise slip curvature, not slip)
        L = np.arange(lh * lw).reshape(lh, lw) + sbase
        sec = []
        if lh >= 3: sec.append((L[:-2, :], L[1:-1, :], L[2:, :]))
        if lw >= 3: sec.append((L[:, :-2], L[:, 1:-1], L[:, 2:]))
        for x0, x1, x2 in sec:
            x0, x1, x2 = x0.ravel(), x1.ravel(), x2.ravel(); rr_ = nlr + np.arange(len(x0))
            Lrow += [rr_, rr_, rr_]; Lcol += [x0, x1, x2]; Lval += [np.ones(len(x0)), -2 * np.ones(len(x0)), np.ones(len(x0))]
            nlr += len(x0)
        # mixed second difference
        if lh >= 2 and lw >= 2:
            x0, x1, x2, x3 = L[:-1, :-1].ravel(), L[:-1, 1:].ravel(), L[1:, :-1].ravel(), L[1:, 1:].ravel(); rr_ = nlr + np.arange(len(x0))
            Lrow += [rr_] * 4; Lcol += [x0, x1, x2, x3]; Lval += [np.ones(len(x0)), -np.ones(len(x0)), -np.ones(len(x0)), np.ones(len(x0))]
            nlr += len(x0)
        tt = t[good]
        log(f"pair {S.k}-{Sn.k}: {m}/{len(t)} corr ({m / max(len(t), 1):.1%}), spacing p5/p50/p95 {np.percentile(tt, 5):.1f}/{np.median(tt):.1f}/{np.percentile(tt, 95):.1f}, lattice {lh}x{lw}")
        pairs.append((S, Sn, pv, ids[pv], wts[pv], m))
NU = NV + nslip
cellA = (D * STEP) ** 2   # area per decimated vertex
Gx = sp.hstack([G, sp.csr_matrix((2 * NT, nslip))]).tocsr()
Mfix = []
if ncr:
    C = sp.csr_matrix((np.concatenate(Cval), (np.concatenate(Crow), np.concatenate(Ccol))), shape=(ncr, NU))
    Mfix.append(a.lam * cellA * (C.T @ C))
    Lm = sp.csr_matrix((np.concatenate(Lval), (np.concatenate(Lrow), np.concatenate(Lcol))), shape=(nlr, NU))
    Mfix.append(a.mu * cellA * (Lm.T @ Lm))
# gauge: weak pull of everything to its current value (tiny), slip ridge
reg = np.full(NU, 1e-6 * cellA); reg[NV:] = a.sreg * cellA
Mfix = (sum(Mfix) if Mfix else sp.csr_matrix((NU, NU))) + sp.diags(reg)
active = np.ones(NT, bool)
Fall = np.concatenate([S.F + S.off for S in sheets])
def assemble():
    global Wd, Mat
    Wd = sp.diags(np.repeat(Ar * active, 2))
    Mat = (Gx.T @ Wd @ Gx + Mfix).tocsr()
assemble()
log(f"system {NU}x{NU}, nnz {Mat.nnz}, {ncr} coupling rows")

# ---------- init: each sheet's grid layout, orientation made positive, rigidly chained onto the previous ----------
U = np.zeros((NU, 2))
for S in sheets:
    g = np.stack([S.rc[:, 1] * D * STEP, S.rc[:, 0] * D * STEP], 1).astype(np.float64)
    U[S.off:S.off + len(S.V)] = g
# orientation of the grid map
Jg = (G @ U[:NV])   # 2T x 2 ; rows (t,d), cols (u,v): J[t] = [[du/dx, du/dy],[dv/dx, dv/dy]]
J = Jg.reshape(NT, 2, 2).transpose(0, 2, 1)
detg = np.linalg.det(J)
flip = np.mean(detg < 0) > 0.5
if flip:
    U[:NV, 0] = -U[:NV, 0]
log(f"grid orientation negative: {flip} (u mirrored for the solve, mirrored back at the end)")


def rigid_to(Asrc, Bdst):
    am, bm = Asrc.mean(0), Bdst.mean(0)
    Uu, _, Vt = np.linalg.svd((Asrc - am).T @ (Bdst - bm))
    R = Uu @ Vt
    if np.linalg.det(R) < 0: R = Uu @ np.diag([1, -1]) @ Vt
    return R, am, bm


def arap_rot(U):
    J = (G @ U[:NV]).reshape(NT, 2, 2).transpose(0, 2, 1)
    Uu, s, Vt = np.linalg.svd(J)
    R = Uu @ Vt
    neg = np.linalg.det(R) < 0
    Uu[neg, :, 1] *= -1; R[neg] = Uu[neg] @ Vt[neg]
    return R, s, J


import pypardiso
BL = []
def prepare():
    global BL
    if not a.pcg:
        PS.factorize(Mat); return
    BL = []
    for S in sheets:
        ix = np.arange(S.off, S.off + len(S.V))
        if hasattr(S, "sl"): ix = np.concatenate([ix, np.arange(*S.sl)])
        sub = Mat[ix][:, ix].tocsr(); ps = pypardiso.PyPardisoSolver(); ps.factorize(sub)
        BL.append((ix, sub, ps))
def precond(r):
    z = np.zeros_like(r)
    for ix, sub, ps in BL: z[ix] = ps.solve(sub, np.ascontiguousarray(r[ix]))
    return z
PS = pypardiso.PyPardisoSolver()
prepare()
def solve2(b):
    if not a.pcg: return PS.solve(Mat, np.ascontiguousarray(b))
    Mop = sla.LinearOperator(Mat.shape, matvec=precond, dtype=np.float64)
    out = np.zeros_like(b); its = []
    for j in range(b.shape[1]):
        cnt = [0]
        def cb(xk): cnt[0] += 1
        out[:, j], info = sla.cg(Mat, b[:, j], x0=U[:, j], M=Mop, rtol=1e-7, maxiter=300, callback=cb); its.append(cnt[0])
    solve2.its = its
    return out


def boundary_verts():
    Fa = Fall[active]
    e = np.concatenate([Fa[:, [0, 1]], Fa[:, [1, 2]], Fa[:, [2, 0]]]); e.sort(1)
    key = e[:, 0] * NV + e[:, 1]
    u, c = np.unique(key, return_counts=True)
    b = np.zeros(NV, bool); be = u[c == 1]; b[be // NV] = True; b[be % NV] = True
    return b
log("factorized")


def energy(U):
    J = (G @ U[:NV]).reshape(NT, 2, 2).transpose(0, 2, 1)
    s = np.linalg.svd(J, compute_uv=False)
    ea = float((Ar * active * ((s - 1) ** 2).sum(1)).sum())
    ec = 0.0
    if ncr:
        r = C @ U; ec = float(a.lam * cellA * (r ** 2).sum())
    return ea, ec, s, np.linalg.det(J)


for it in range(a.iters):
    R, s, J = arap_rot(U)
    # rhs: G^T W R (per coordinate: R rows), plus reg * U (gauge)
    Rr = R.transpose(0, 2, 1).reshape(2 * NT, 2)   # same layout as G @ U
    b = Gx.T @ (Wd @ Rr) + reg[:, None] * U
    U = solve2(b)
    if a.pcg and it % 5 == 0: log(f"pcg iterations {solve2.its}")
    if it == 0: log(f"solve rel residual {np.linalg.norm(Mat @ U - b) / np.linalg.norm(b):.2e}")
    ea, ec, s, dt = energy(U)
    s, dt = s[active], dt[active]
    ar = s[:, 0] * s[:, 1]; an = s[:, 0] / np.maximum(s[:, 1], 1e-12)
    log(f"iter {it}: E_arap {ea:.4g} E_couple {ec:.4g}  area p50 {np.median(ar):.4f} |log area| p95 {np.percentile(np.abs(np.log(np.maximum(ar, 1e-9))), 95):.4f} angle p50 {np.median(an):.4f} p95 {np.percentile(an, 95):.4f} flipped {(dt <= 0).mean():.5f}")
    if a.tear > 0 and it > 0 and it % a.tear_every == 0 and it <= a.tear_until:
        J = (G @ U[:NV]).reshape(NT, 2, 2).transpose(0, 2, 1); sv = np.linalg.svd(J, compute_uv=False)
        strain = np.maximum(np.abs(np.log(np.maximum(sv[:, 0] * sv[:, 1], 1e-9))), np.log(sv[:, 0] / np.maximum(sv[:, 1], 1e-9)))
        bv = boundary_verts()
        cand = active & (strain > a.tear) & bv[Fall].any(1)
        if cand.any():
            active[cand] = False; assemble(); prepare()
        log(f"tear: {int(cand.sum())} triangles cut (total {int((~active).sum())}, {(~active).mean():.3%})")
np.save(f"{a.out}/U_d{D}.npy", U)
np.save(f"{a.out}/active_d{D}.npy", active)

# ---------- write full-res charts (shared frame) ----------
Uv = U[:NV].copy()
if flip: Uv[:, 0] = -Uv[:, 0]
Uv -= Uv.min(0) - 2
for S in sheets:
    g = -np.ones((2, S.h, S.w))
    g[0][S.ok] = Uv[S.off:S.off + len(S.V), 0]; g[1][S.ok] = Uv[S.off:S.off + len(S.V), 1]
    H0, W0 = S.H, S.W
    Rg, Cg = np.mgrid[0:H0, 0:W0] / float(D)
    r0 = np.minimum(np.floor(Rg).astype(int), S.h - 1); c0 = np.minimum(np.floor(Cg).astype(int), S.w - 1)
    r1 = np.minimum(r0 + 1, S.h - 1); c1 = np.minimum(c0 + 1, S.w - 1); fr = Rg - r0; fc = Cg - c0
    good = np.ones((H0, W0), bool); acc = np.zeros((2, H0, W0))
    for aa, bb, wt in [(r0, c0, (1 - fr) * (1 - fc)), (r0, c1, (1 - fr) * fc), (r1, c0, fr * (1 - fc)), (r1, c1, fr * fc)]:
        good &= (g[0, aa, bb] >= 0) | (wt == 0); acc += wt * np.where(g[:, aa, bb] >= 0, g[:, aa, bb], 0)
    nr = np.clip(np.rint(Rg).astype(int), 0, S.h - 1); nc = np.clip(np.rint(Cg).astype(int), 0, S.w - 1)
    up = np.where(good, acc, g[:, nr, nc])
    up[:, ~S.okf] = -1; up[:, (up[0] < 0) | (up[1] < 0)] = -1
    od = f"{a.out}/{S.k:06d}"; os.makedirs(od, exist_ok=True)
    up.astype(np.float32).tofile(f"{od}/joint.uv.f32")
    json.dump({"h": H0, "w": W0, "dec": D, "uv_max": [float(up[0].max()), float(up[1].max())], "args": vars(a)}, open(f"{od}/chart.json", "w"))
log("done")
