"""jgs.py SEGROOT OUTDIR --init PAT [options]: joint thin-shell flattening of a whole sheet stack by block Gauss-Seidel.

Every sheet is an elastic shell made near-isometric (ARAP) to its rest geometry (--metricseg: e.g. Gaussian-smoothed meshes,
so buckles / crumples finer than the smoothing are flattened out by controlled stretch, which the strain map reports against
the raw mesh). Neighbouring sheets k, k+1 are tied through normal-ray correspondences (jflat.py's corr_K_dD.npz): the mean
chart offset per --agg cell, UV_{k+1}(q) - UV_k(p), must equal a slip field S_k (bilinear lattice, --cell) whose curvature
costs --mu: sheets may slide past one another smoothly, but crack-split pieces and crease zones must sit where their
neighbours put them. Triangles strained over --tear at a boundary are cut (fracture), so cracks open instead of smearing.
Solved per sheet (unknowns U_k and S_k, neighbours fixed; one pardiso factorisation per sheet), forward and backward sweeps,
started from --init charts (full-res [2][h][w], e.g. registered qual charts) so the stack's global placement starts right.

Writes OUTDIR/NNNNNN/jgs.uv.f32 (full res, bilinear from the dec grid; surfrender --uv), OUTDIR/log.txt, OUTDIR/state.npz."""
import sys, os, time, json, argparse
import numpy as np, tifffile, scipy.sparse as sp, pypardiso

ap = argparse.ArgumentParser()
ap.add_argument("seg"); ap.add_argument("out")
ap.add_argument("--init", required=True)
ap.add_argument("--metricseg", default=None)
ap.add_argument("--sheets", nargs=2, type=int, default=[1, 52])
ap.add_argument("--dec", type=int, default=8)
ap.add_argument("--corrdir", required=True)
ap.add_argument("--sweeps", type=int, default=30)
ap.add_argument("--lam", type=float, default=0.01)
ap.add_argument("--mu", type=float, default=0.01)
ap.add_argument("--cell", type=float, default=64.0)
ap.add_argument("--agg", type=float, default=64.0)
ap.add_argument("--cut", type=float, default=3.0)
ap.add_argument("--tear", type=float, default=0.0)
ap.add_argument("--tear-every", type=int, default=5)
ap.add_argument("--tear-until", type=int, default=20)
ap.add_argument("--anchor", type=float, default=1e-3)   # weak pull of every vertex to its init chart position (keeps torn-off pieces from drifting)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
LOG = open(f"{a.out}/log.txt", "a"); T0 = time.time()
def log(*s):
    m = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in s); print(m, flush=True); LOG.write(m + "\n"); LOG.flush()
log("args", vars(a))
STEP = 4.0; D = a.dec; cellA = (D * STEP) ** 2


def load(root, k):
    X = np.stack([tifffile.imread(f"{root}/{k:06d}/{c}.tif").astype(np.float64) for c in "xyz"], -1)
    return X, (X >= 0).all(-1)


class Sh: pass
SH = []
for k in range(a.sheets[0], a.sheets[1] + 1):
    S = Sh(); S.k = k
    X, ok = load(a.seg, k); S.H, S.W = X.shape[:2]; S.okf = ok
    Xr = load(a.metricseg, k)[0] if a.metricseg else X
    okd = ok[::D, ::D]; S.h, S.w = okd.shape
    idx = -np.ones((S.h, S.w), np.int64); idx[okd] = np.arange(okd.sum()); S.idx, S.ok = idx, okd
    S.V = Xr[::D, ::D][okd]; S.Vraw = X[::D, ::D][okd]; S.N = len(S.V)
    rr, cc = np.nonzero(okd); S.rc = np.stack([rr, cc], 1)
    tl, tr, bl, br = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    f1 = np.stack([tl, bl, tr], -1).reshape(-1, 3); f2 = np.stack([tr, bl, br], -1).reshape(-1, 3)
    F = np.concatenate([f1[(f1 >= 0).all(1)], f2[(f2 >= 0).all(1)]])
    el = np.stack([np.linalg.norm(S.Vraw[F[:, i]] - S.Vraw[F[:, (i + 1) % 3]], axis=1) for i in range(3)], 1)
    med = np.median(el[:, [0, 2]])
    keep = (el[:, 0] < a.cut * med) & (el[:, 2] < a.cut * med) & (el[:, 1] < a.cut * med * 1.5) & (el.min(1) > 0.05 * med)
    S.F = F[keep]; T = len(S.F)
    A_, B_, C_ = S.V[S.F[:, 0]], S.V[S.F[:, 1]], S.V[S.F[:, 2]]; e1, e2 = B_ - A_, C_ - A_
    x = e1 / np.linalg.norm(e1, axis=1, keepdims=True); n = np.cross(e1, e2); Ar = 0.5 * np.linalg.norm(n, axis=1)
    n /= (2 * Ar)[:, None]; y = np.cross(n, x)
    E = np.stack([np.stack([(e1 * x).sum(1), np.zeros(T)], 1), np.stack([(e2 * x).sum(1), (e2 * y).sum(1)], 1)], 1)
    Ei = np.linalg.inv(E)
    rows, cols, vals = [], [], []
    for d in range(2):
        r = np.arange(T) * 2 + d
        rows += [r, r, r]; cols += [S.F[:, 0], S.F[:, 1], S.F[:, 2]]; vals += [-(Ei[:, d, 0] + Ei[:, d, 1]), Ei[:, d, 0], Ei[:, d, 1]]
    S.G = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * T, S.N))
    S.Ar = Ar; S.T = T; S.active = np.ones(T, bool)
    # init chart at the dec vertices
    U0 = np.fromfile(a.init.format(k=f"{k:06d}"), np.float32).reshape(2, S.H, S.W)[:, ::D, ::D]
    S.U = np.stack([U0[0][okd], U0[1][okd]], 1).astype(np.float64)
    S.uok = (S.U >= 0).all(1)
    if not S.uok.all():   # vertices the init chart lacks: nearest valid vertex's chart + its grid offset
        from scipy.spatial import cKDTree
        t = cKDTree(S.rc[S.uok]); _, j = t.query(S.rc[~S.uok]); src = np.nonzero(S.uok)[0][j]
        S.U[~S.uok] = S.U[src] + (S.rc[~S.uok] - S.rc[src])[:, ::-1] * D * STEP
    SH.append(S)
    log(f"sheet {k}: {S.N} verts {T} tris ({(~keep).sum()} cut), init missing {(~S.uok).sum()}")
K = len(SH)
# orientation: the init charts' handedness (mirror u for the solve if negative)
J0 = (SH[K // 2].G @ SH[K // 2].U).reshape(-1, 2, 2).transpose(0, 2, 1)
FLIP = np.mean(np.linalg.det(J0) < 0) > 0.5
if FLIP:
    for S in SH: S.U[:, 0] = -S.U[:, 0]
log(f"mirrored for the solve: {FLIP}")

# ---------- pair coupling matrices ----------
def bilin(S, r, c):
    rd, cd = r / D, c / D
    r0 = np.floor(np.nan_to_num(rd)).astype(int); c0 = np.floor(np.nan_to_num(cd)).astype(int); fr = rd - r0; fc = cd - c0
    good = (r0 >= 0) & (c0 >= 0) & (r0 + 1 < S.h) & (c0 + 1 < S.w) & np.isfinite(rd) & np.isfinite(cd)
    r0 = np.clip(r0, 0, S.h - 2); c0 = np.clip(c0, 0, S.w - 2)
    ids = np.stack([S.idx[r0, c0], S.idx[r0, c0 + 1], S.idx[r0 + 1, c0], S.idx[r0 + 1, c0 + 1]], 1)
    wts = np.stack([(1 - fr) * (1 - fc), (1 - fr) * fc, fr * (1 - fc), fr * fc], 1)
    return ids, np.nan_to_num(wts), good & (ids >= 0).all(1)


class Pr: pass
PR = []
for S, Sn in zip(SH[:-1], SH[1:]):
    z = np.load(f"{a.corrdir}/corr_{S.k:06d}_d{D}.npz"); fr, fc, good = z["fr"], z["fc"], z["good"]
    ids, wts, g2 = bilin(Sn, fr, fc); good = good & g2
    pv = np.nonzero(good)[0]; m = len(pv)
    ag = a.agg / STEP / D
    cid = (S.rc[pv, 0] // ag).astype(np.int64) * 100000 + (S.rc[pv, 1] // ag).astype(np.int64)
    uc, inv, cnt = np.unique(cid, return_inverse=True, return_counts=True); sc = 1.0 / np.sqrt(cnt[inv]); nr = len(uc)
    cs = a.cell / STEP
    lh = int(np.ceil((S.H - 1) / cs)) + 1; lw = int(np.ceil((S.W - 1) / cs)) + 1
    r = S.rc[pv, 0] * D / cs; c = S.rc[pv, 1] * D / cs
    r0 = np.minimum(np.floor(r).astype(int), lh - 2); c0 = np.minimum(np.floor(c).astype(int), lw - 2); a1 = r - r0; b1 = c - c0
    lid = np.stack([r0 * lw + c0, r0 * lw + c0 + 1, (r0 + 1) * lw + c0, (r0 + 1) * lw + c0 + 1], 1)
    lwt = np.stack([(1 - a1) * (1 - b1), (1 - a1) * b1, a1 * (1 - b1), a1 * b1], 1)
    P = Pr(); P.nS = lh * lw
    P.A = sp.csr_matrix((-sc, (inv, pv)), shape=(nr, S.N))                                                  # own (k)
    P.B = sp.csr_matrix(((wts[pv] * sc[:, None]).ravel(), (np.repeat(inv, 4), ids[pv].ravel())), shape=(nr, Sn.N))   # next (k+1)
    P.L = sp.csr_matrix(((lwt * sc[:, None]).ravel(), (np.repeat(inv, 4), lid.ravel())), shape=(nr, P.nS))
    Lg = np.arange(P.nS).reshape(lh, lw); rows = []
    for x0, x1, x2 in ((Lg[:-2], Lg[1:-1], Lg[2:]), (Lg[:, :-2], Lg[:, 1:-1], Lg[:, 2:])):
        rows.append((x0.ravel(), x1.ravel(), x2.ravel(), 1, -2, 1))
    rr_, cc_, vv_ = [], [], []; n0 = 0
    for x0, x1, x2, v0, v1, v2 in rows:
        rI = n0 + np.arange(len(x0)); rr_ += [rI, rI, rI]; cc_ += [x0, x1, x2]; vv_ += [np.full(len(x0), v0), np.full(len(x0), v1), np.full(len(x0), v2)]; n0 += len(x0)
    x0, x1, x2, x3 = Lg[:-1, :-1].ravel(), Lg[:-1, 1:].ravel(), Lg[1:, :-1].ravel(), Lg[1:, 1:].ravel(); rI = n0 + np.arange(len(x0))
    rr_ += [rI] * 4; cc_ += [x0, x1, x2, x3]; vv_ += [np.ones(len(x0)), -np.ones(len(x0)), -np.ones(len(x0)), np.ones(len(x0))]; n0 += len(x0)
    P.Lm = sp.csr_matrix((np.concatenate(vv_), (np.concatenate(rr_), np.concatenate(cc_))), shape=(n0, P.nS))
    # slip init: least squares from the init charts
    r0_ = P.A @ S.U + P.B @ Sn.U
    LtL = (P.L.T @ P.L + 1e-3 * sp.eye(P.nS)).tocsc()
    P.S = np.stack([sp.linalg.spsolve(LtL, P.L.T @ r0_[:, j]) for j in range(2)], 1) if nr else np.zeros((P.nS, 2))
    PR.append(P)
    log(f"pair {S.k}-{Sn.k}: {m} corr in {nr} cells, lattice {lh}x{lw}")
import scipy.sparse.linalg  # noqa

lam, mu = a.lam * cellA, a.mu * cellA
EPS = 1e-6 * cellA; ANC = a.anchor * cellA
for S in SH: S.U0 = S.U.copy()


def block(i):
    """sheet i's block matrix over [U_i ; S_i] (S_i: slip of pair i, i+1, if any)"""
    S = SH[i]
    Wd = sp.diags(np.repeat(S.Ar * S.active, 2))
    Muu = S.G.T @ Wd @ S.G + (EPS + ANC) * sp.eye(S.N)
    if i > 0: Muu = Muu + lam * (PR[i - 1].B.T @ PR[i - 1].B)
    if i < K - 1:
        P = PR[i]; Al = sp.hstack([P.A, -P.L]).tocsr()
        M = sp.bmat([[Muu, None], [None, mu * (P.Lm.T @ P.Lm) + EPS * sp.eye(P.nS)]]) + lam * (Al.T @ Al)
    else:
        M = Muu
    M = M.tocsr(); ps = pypardiso.PyPardisoSolver(); ps.factorize(M)
    return M, ps


BLK = [block(i) for i in range(K)]
log("factorised all blocks")


def rot(S):
    J = (S.G @ S.U).reshape(S.T, 2, 2).transpose(0, 2, 1)
    Uu, sv, Vt = np.linalg.svd(J); R = Uu @ Vt
    neg = np.linalg.det(R) < 0; Uu[neg, :, 1] *= -1; R[neg] = Uu[neg] @ Vt[neg]
    return R, sv, J


def solve_block(i):
    S = SH[i]; M, ps = BLK[i]
    R, _, _ = rot(S)
    Wd = sp.diags(np.repeat(S.Ar * S.active, 2))
    bu = S.G.T @ (Wd @ R.transpose(0, 2, 1).reshape(2 * S.T, 2)) + EPS * S.U + ANC * S.U0
    if i > 0:
        P = PR[i - 1]; bu = bu - lam * (P.B.T @ (P.A @ SH[i - 1].U - P.L @ P.S))
    if i < K - 1:
        P = PR[i]; Al = sp.hstack([P.A, -P.L]).tocsr()
        b = np.concatenate([bu, EPS * P.S]) - lam * (Al.T @ (P.B @ SH[i + 1].U))
        x = ps.solve(M, np.ascontiguousarray(b)); S.U = x[:S.N]; P.S = x[S.N:]
    else:
        S.U = ps.solve(M, np.ascontiguousarray(bu))


def stats():
    la, an, fl, ec = [], [], [], 0.0
    for S in SH:
        _, sv, J = rot(S); sv = sv[S.active]; dt = np.linalg.det(J)[S.active]
        la.append(np.abs(np.log(np.maximum(sv[:, 0] * sv[:, 1], 1e-9)))); an.append(sv[:, 0] / np.maximum(sv[:, 1], 1e-9)); fl.append(dt <= 0)
    for i, P in enumerate(PR):
        r = P.A @ SH[i].U + P.B @ SH[i + 1].U - P.L @ P.S; ec += float((r ** 2).sum())
    la, an, fl = np.concatenate(la), np.concatenate(an), np.concatenate(fl)
    return f"|log area| p50 {np.median(la):.4f} p95 {np.percentile(la, 95):.4f} angle p50 {np.median(an):.4f} p95 {np.percentile(an, 95):.4f} flipped {fl.mean():.5f} couple-res {np.sqrt(ec / max(1, sum(P.A.shape[0] for P in PR))):.2f} vox"


log("init:", stats())
for sw in range(a.sweeps):
    order = list(range(K)) if sw % 2 == 0 else list(range(K - 1, -1, -1))
    for i in order: solve_block(i)
    if sw % 5 == 4 or sw == a.sweeps - 1: log(f"sweep {sw}:", stats())
    if a.tear > 0 and sw > 0 and sw % a.tear_every == 0 and sw <= a.tear_until:
        nc = 0
        for i, S in enumerate(SH):
            _, sv, _ = rot(S)
            strain = np.maximum(np.abs(np.log(np.maximum(sv[:, 0] * sv[:, 1], 1e-9))), np.log(sv[:, 0] / np.maximum(sv[:, 1], 1e-9)))
            Fa = S.F[S.active]; e = np.concatenate([Fa[:, [0, 1]], Fa[:, [1, 2]], Fa[:, [2, 0]]]); e.sort(1)
            u, c = np.unique(e[:, 0] * S.N + e[:, 1], return_counts=True); bv = np.zeros(S.N, bool); be = u[c == 1]; bv[be // S.N] = True; bv[be % S.N] = True
            cand = S.active & (strain > a.tear) & bv[S.F].any(1)
            if cand.any(): S.active[cand] = False; BLK[i] = block(i); nc += int(cand.sum())
        log(f"tear: {nc} triangles cut (total {sum(int((~S.active).sum()) for S in SH)})")

# ---------- write ----------
np.savez_compressed(f"{a.out}/state.npz", **{f"U{S.k}": S.U for S in SH}, **{f"A{S.k}": S.active for S in SH})
for S in SH:
    if FLIP: S.U[:, 0] = -S.U[:, 0]
lo = np.min([S.U.min(0) for S in SH], 0); shift = 2 - np.minimum(lo, 2)   # keep the init frame unless something went below 2
for S in SH:
    Uv = S.U + shift
    g = -np.ones((2, S.h, S.w)); g[0][S.ok] = Uv[:, 0]; g[1][S.ok] = Uv[:, 1]
    Rg, Cg = np.mgrid[0:S.H, 0:S.W] / float(D)
    r0 = np.minimum(np.floor(Rg).astype(int), S.h - 1); c0 = np.minimum(np.floor(Cg).astype(int), S.w - 1)
    r1 = np.minimum(r0 + 1, S.h - 1); c1 = np.minimum(c0 + 1, S.w - 1); fr = Rg - r0; fc = Cg - c0
    good = np.ones((S.H, S.W), bool); acc = np.zeros((2, S.H, S.W))
    for aa, bb, wt in [(r0, c0, (1 - fr) * (1 - fc)), (r0, c1, (1 - fr) * fc), (r1, c0, fr * (1 - fc)), (r1, c1, fr * fc)]:
        good &= S.ok[aa, bb] | (wt == 0); acc += wt * np.where(S.ok[aa, bb], g[:, aa, bb], 0)
    nr = np.clip(np.rint(Rg).astype(int), 0, S.h - 1); nc_ = np.clip(np.rint(Cg).astype(int), 0, S.w - 1)
    up = np.where(good, acc, g[:, nr, nc_]); up[:, ~S.okf] = -1; up[:, (up[0] < 0) | (up[1] < 0)] = -1
    od = f"{a.out}/{S.k:06d}"; os.makedirs(od, exist_ok=True)
    up.astype(np.float32).tofile(f"{od}/jgs.uv.f32")
log(f"written, frame shift {shift}")
