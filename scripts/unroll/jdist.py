"""jdist.py SEGROOT K0 K1 NAME=PATTERN ...: full-res per-sheet distortion of charts (as inkqual distort.py), per sheet and median."""
import sys, numpy as np, tifffile
seg, k0, k1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
charts = dict(x.split("=", 1) for x in sys.argv[4:])
print("chart\tsheet\tarea_p50\tlogarea_p95\tangle_p50\tangle_p95\tflipped")
acc = {n: [] for n in charts}
for k in range(k0, k1 + 1):
    s = f"{k:06d}"
    X = np.stack([tifffile.imread(f"{seg}/{s}/{c}.tif").astype(np.float64) for c in "xyz"], -1); h, w = X.shape[:2]
    ok = (X >= 0).all(-1)
    idx = -np.ones((h, w), np.int64); idx[ok] = np.arange(ok.sum())
    tl, tr, bl, br = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    f1 = np.stack([tl, bl, tr], -1).reshape(-1, 3); f2 = np.stack([tr, bl, br], -1).reshape(-1, 3)
    F = np.concatenate([f1[(f1 >= 0).all(1)], f2[(f2 >= 0).all(1)]]); V = X[ok]
    for n, pat in charts.items():
        try: c = np.fromfile(pat.format(k=s), np.float32).reshape(2, h, w).astype(np.float64)
        except FileNotFoundError: continue
        P = np.stack([c[0][ok], c[1][ok]], 1)
        Fk = F[(P[F] >= 0).all((1, 2))]
        a, b, d = V[Fk[:, 0]], V[Fk[:, 1]], V[Fk[:, 2]]; e1, e2 = b - a, d - a
        x = e1 / np.linalg.norm(e1, axis=1, keepdims=True); nn = np.cross(e1, e2); nn /= np.linalg.norm(nn, axis=1, keepdims=True); y = np.cross(nn, x)
        S = np.stack([np.stack([(e1 * x).sum(1), (e2 * x).sum(1)], 1), np.stack([(e1 * y).sum(1), (e2 * y).sum(1)], 1)], 1)
        T = np.stack([P[Fk[:, 1]] - P[Fk[:, 0]], P[Fk[:, 2]] - P[Fk[:, 0]]], 2)
        good = np.abs(np.linalg.det(S)) > 1e-9
        J = T[good] @ np.linalg.inv(S[good]); sv = np.linalg.svd(J, compute_uv=False); dt = np.linalg.det(J)
        if np.mean(dt < 0) > 0.5: dt = -dt
        ar, an = sv[:, 0] * sv[:, 1], sv[:, 0] / np.maximum(sv[:, 1], 1e-12); la = np.abs(np.log(np.maximum(ar, 1e-12)))
        r = (np.median(ar), np.percentile(la, 95), np.median(an), np.percentile(an, 95), (dt <= 0).mean())
        acc[n].append(r)
        print(f"{n}\t{k}\t" + "\t".join(f"{v:.4f}" for v in r), flush=True)
for n, v in acc.items():
    if v: print(f"{n}\tMED\t" + "\t".join(f"{x:.4f}" for x in np.median(np.array(v), 0)))
