#!/usr/bin/env python3
"""wds_parity.py: villa's winding training data (its own Python) against nwc's (lib/wds.c, examples/winding.c).

  wds_parity.py --villa DIR --nwc BUILD/examples/winding index SHEETS.json WORK [--side 192]
      villa's build_or_load_window_index over the same .sfc surfaces (their meta.json, dumped by `winding dumpsurf --meta`)
      against `winding index`: the same scrolls, patches, bboxes, areas and windows in the same order.
  wds_parity.py --villa DIR --nwc BUILD/examples/winding item INDEX.json WORK IDX...
      JointAtlasDataset(index, "val")[IDX] (joint_train's settings) against `winding item INDEX val IDX`: villa reads the
      cubes and the (upsampled) surface windows nwc read, then every output is compared.

DIR is a copy of villa 514d256b8's vesuvius/src/vesuvius/neural_tracing/winding_models: atlas_winding/ and atlas_surface's
files (at DIR's top, or in DIR/atlas_surface). vc_reader (a C++ extension) is stubbed: tifxyz.read gives the grids
`winding dumpsurf` writes. Needs numpy, scipy and torch (forlindesk2: /data/inksdk-venv/bin/python).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import types

import numpy as np


def villa_package(villa):
    """vesuvius.neural_tracing.winding_models.{atlas_winding,atlas_surface} from DIR, without vesuvius's own __init__s."""
    root = tempfile.mkdtemp(prefix="wdsv_")
    pkg = os.path.join(root, "vesuvius", "neural_tracing", "winding_models")
    os.makedirs(pkg)
    for d in ("vesuvius", "vesuvius/neural_tracing", "vesuvius/neural_tracing/winding_models"):
        open(os.path.join(root, d, "__init__.py"), "w").close()
    os.symlink(os.path.join(villa, "atlas_winding"), os.path.join(pkg, "atlas_winding"))
    surf = os.path.join(pkg, "atlas_surface")
    os.makedirs(surf)
    open(os.path.join(surf, "__init__.py"), "w").close()
    src = os.path.join(villa, "atlas_surface") if os.path.isfile(os.path.join(villa, "atlas_surface", "dataset.py")) else villa
    for f in ("dataset.py", "geometry.py"):
        os.symlink(os.path.join(src, f), os.path.join(surf, f))
    sys.path.insert(0, root)
    # vc_reader stubs: tifxyz.read on a `winding dumpsurf` directory; open_zarr unused (tests supply volumes)
    vc = types.ModuleType("vc_reader")
    tx = types.ModuleType("vc_reader.tifxyz")
    rd = types.ModuleType("vc_reader.reader")

    class Surf:
        def __init__(self, path):
            r, c = map(int, open(os.path.join(path, "shape.txt")).read().split())
            self.xyz = np.fromfile(os.path.join(path, "xyz.f32"), np.float32).reshape(r, c, 3)
            self.valid = np.fromfile(os.path.join(path, "valid.u8"), np.uint8).reshape(r, c).astype(bool)

    tx.read = lambda path, **kw: Surf(path)
    rd.MemoryCache = lambda *a, **k: None
    rd.open_zarr = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("open_zarr is stubbed"))
    vc.tifxyz, vc.reader = tx, rd
    sys.modules.update({"vc_reader": vc, "vc_reader.tifxyz": tx, "vc_reader.reader": rd})
    import vesuvius.neural_tracing.winding_models.atlas_winding.dataset as wd
    return wd


def tail(p, n=3):
    return "/".join(os.path.normpath(p).split("/")[-n:])


def cmd_index(a, wd):
    cfg = json.load(open(a.sheets))["data"]
    work = os.path.abspath(a.work)
    sources = []
    for d, v in zip(cfg["patches_dir"], cfg["patch_volumes"]):
        pyd = os.path.join(work, "py", tail(d, 2))
        for f in sorted(os.listdir(d)):
            if f.endswith(".sfc") and not os.path.isfile(os.path.join(pyd, f, "meta.json")):
                subprocess.run([a.nwc, "dumpsurf", os.path.join(d, f), os.path.join(pyd, f), "--meta"], check=True)
        sources.append({"scroll": os.path.basename(os.path.dirname(pyd)), "patches_dir": pyd, "volume": v})
    pyix, cix = os.path.join(work, "index_villa.json"), os.path.join(work, "index_nwc.json")
    for p in (pyix, cix):
        if os.path.exists(p):
            os.remove(p)
    py = wd.build_or_load_window_index(sources, pyix, max_val_windows=a.max_val, side=a.side)
    subprocess.run([a.nwc, "index", a.sheets, cix, "--side", str(a.side), "--max-val", str(a.max_val)], check=True)
    c = json.load(open(cix))
    bad = 0
    if py["side"] != c["side"] or len(py["scrolls"]) != len(c["scrolls"]):
        print("side / scroll count differ"), sys.exit(1)
    for ps, cs in zip(py["scrolls"], c["scrolls"]):
        if (ps["scroll"], ps["volume"], len(ps["patches"])) != (cs["scroll"], cs["volume"], len(cs["patches"])):
            print("scroll differs:", ps["scroll"], cs["scroll"], len(ps["patches"]), len(cs["patches"])), sys.exit(1)
        for pp, cp in zip(ps["patches"], cs["patches"]):
            if tail(pp["path"]) != tail(cp["path"]) or pp["bbox_min"] != cp["bbox_min"] or pp["bbox_max"] != cp["bbox_max"] or pp["area"] != cp["area"]:
                bad += 1
                if bad < 5:
                    print("patch differs:", pp, cp)
    for k in ("train_windows", "val_windows"):
        if py[k] != c[k]:
            n = sum(x != y for x, y in zip(py[k], c[k]))
            print(f"{k}: villa {len(py[k])}, nwc {len(c[k])}, {n} differ in order")
            bad += 1
    # byte-level: villa's file with the py paths mapped to nwc's
    txt = open(pyix).read()
    for d in cfg["patches_dir"]:
        txt = txt.replace(json.dumps(os.path.join(work, "py", tail(d, 2)))[1:-1], json.dumps(d)[1:-1])
    same = txt == open(cix).read()
    np_ = sum(len(s["patches"]) for s in c["scrolls"])
    print(f"index: {len(c['scrolls'])} scrolls, {np_} patches, {len(c['train_windows'])} train / {len(c['val_windows'])} val windows; "
          f"{'identical' if not bad else f'{bad} differences'}; JSON bytes {'identical' if same else 'differ'}")
    sys.exit(1 if bad else 0)


class VolStub:
    """A volume that serves the cubes `winding item` read (its a<k>/ attempts), and says which attempt is current."""

    def __init__(self, shape, attempts, on_read):
        self.shape, self.attempts, self.on_read = shape, attempts, on_read

    def __getitem__(self, sl):
        z, y, x = (s.start for s in sl)
        for a in self.attempts:
            if a["low"] == (x, y, z):
                self.on_read(a)
                return a["ct"]
        raise RuntimeError(f"villa read a cube nwc did not: x y z {x} {y} {z}")


def cmp(name, a, b, out):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        out.append(f"{name}: shape {a.shape} vs {b.shape}")
        return False
    if a.dtype.kind == "f":
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        ne = int((a != b).sum())
        out.append(f"{name}: {a.size - ne}/{a.size} identical" + (f", max |diff| {d.max():.3g}" if ne else ""))
    else:
        ne = int((a != b).sum())
        out.append(f"{name}: {a.size - ne}/{a.size} identical")
    return ne == 0


def cmd_item(a, wd):
    import vesuvius.neural_tracing.winding_models.atlas_surface.dataset as sd
    work = os.path.abspath(a.work)
    ix = json.load(open(a.index))
    bad = 0
    for idx in a.idx:
        o = os.path.join(work, f"val{idx}")
        r = subprocess.run([a.nwc, "item", a.index, "val", str(idx), o], capture_output=True, text=True)
        print(r.stdout.strip() or r.stderr.strip())
        if r.returncode:
            bad += 1
            continue
        S = a.side
        atts = []
        k = 0
        while os.path.isdir(os.path.join(o, f"a{k}")):
            ad = os.path.join(o, f"a{k}")
            low = tuple(map(int, open(os.path.join(ad, "low.txt")).read().split()))
            surfs = {}
            j = 0
            while os.path.isdir(os.path.join(ad, f"s{j}")):
                sdir = os.path.join(ad, f"s{j}")
                surfs[open(os.path.join(sdir, "path.txt")).read()] = sdir
                j += 1
            atts.append({"low": low, "ct": np.fromfile(os.path.join(ad, "ct.u8"), np.uint8).reshape(S, S, S), "surfs": surfs})
            k += 1
        ds = sd.JointAtlasDataset(ix, "val", cache_dir=None, side=S, grid_size=49, spacing=5.0, max_surface_sheets=7, multiview_fraction=0.0,
                                  unlabeled_manifest=None, unlabeled_fraction=0.0, pseudo_manifest=None, pseudo_fraction=0.0)
        cur = {}

        def on_read(at):
            cur["a"] = at
            ds._patch_cache.clear()

        vols = {}

        def get_volume(s_idx):
            if s_idx not in vols:
                zj = json.load(open(os.path.join(ix["scrolls"][s_idx]["volume"], "zarr.json")))
                vols[s_idx] = VolStub(tuple(zj["shape"]), atts, on_read)
            return vols[s_idx]

        ds._get_volume = get_volume
        sys.modules["vc_reader.tifxyz"].read = lambda path, **kw: SurfDir(cur["a"]["surfs"][path])
        sd.tifxyz.read = sys.modules["vc_reader.tifxyz"].read
        it = ds[idx]
        f = lambda n, t, sh=None: np.fromfile(os.path.join(o, n), t).reshape(sh) if sh else np.fromfile(os.path.join(o, n), t)
        M = it["anchor_zyx"].shape[0]
        out = []
        ok = all([
            cmp("low_xyz", it["low_xyz"].numpy(), np.array(tuple(map(int, open(os.path.join(o, "info.txt")).readline().split()[1:])))[:3], out),
            cmp("ct", it["ct"].numpy(), f("ct.u8", np.uint8, (S, S, S)), out),
            cmp("target_band", it["target_band"].numpy(), f("band.u8", np.uint8, (S, S, S)), out),
            cmp("code", it["code"].numpy(), f("code.u8", np.uint8, (S, S, S)), out),
            cmp("target_normal", it["target_normal"].numpy(), f("normal.i8", np.int8, (3, S, S, S)), out),
            cmp("pts_zyx", it["pts_zyx"].numpy(), f("pts.f32", np.float32, (-1, 3)), out),
            cmp("pts_sid", it["pts_sid"].numpy(), f("sid.i64", np.int64), out),
            cmp("pts_valid", it["pts_valid"].numpy(), f("pvalid.u8", np.uint8).astype(bool), out),
            cmp("anchor_zyx", it["anchor_zyx"].numpy(), f("anchor.f32", np.float32, (-1, 3)), out),
            cmp("frame_zyx", it["frame_zyx"].numpy(), f("frame.f32", np.float32, (-1, 3, 3)), out),
            cmp("gt_pts", it["gt_pts_33"].numpy(), f("gtp.f32", np.float32, (-1, 49, 49, 3)), out),
            cmp("gt_valid", it["gt_valid_33"].numpy(), f("gtv.u8", np.uint8, (-1, 49, 49)).astype(bool), out),
        ])
        info = dict(l.split(None, 1) for l in open(os.path.join(o, "info.txt")).read().splitlines())
        ok &= int(info["dominant_axis"]) == int(it["dominant_axis"]) and int(info["num_sheets"]) == int(it["num_sheets"])
        out.append(f"dominant_axis {int(it['dominant_axis'])} / {info['dominant_axis']}, num_sheets {int(it['num_sheets'])} / {info['num_sheets']}, "
                   f"{M} surface sheets, {int(it['pts_valid'].sum())} points")
        print(f"val {idx}: {'IDENTICAL' if ok else 'DIFFERS'}\n  " + "\n  ".join(out))
        bad += not ok
    sys.exit(1 if bad else 0)


def cmd_aug(a, wd):
    """_apply_3d_aug and the sheets' flip and transpose: villa's, on nwc's val item (identical to villa's: `item`), against nwc's
    with the same flips and transpose forced (winding item --aug)."""
    import itertools
    import vesuvius.neural_tracing.winding_models.atlas_surface.dataset as sd
    work = os.path.abspath(a.work)
    S, bad, n = a.side, 0, 0
    for idx in a.idx:
        base = os.path.join(work, f"val{idx}")
        if not os.path.isfile(os.path.join(base, "info.txt")):
            subprocess.run([a.nwc, "item", a.index, "val", str(idx), base], check=True, capture_output=True)
        f = lambda o, nm, t, sh=None: np.fromfile(os.path.join(o, nm), t).reshape(sh) if sh else np.fromfile(os.path.join(o, nm), t)
        info = dict(l.split(None, 1) for l in open(os.path.join(base, "info.txt")).read().splitlines())
        last = os.path.join(base, f"a{int(info['attempts']) - 1}")
        lx, ly, lz = map(int, open(os.path.join(last, "low.txt")).read().split())
        lo_zyx = np.array([lz, ly, lx], np.float32)
        sheets = []
        j = 0
        while os.path.isdir(os.path.join(last, f"s{j}")):
            g = SurfDir(os.path.join(last, f"s{j}"))
            v = g.valid & np.isfinite(g.xyz).all(-1) & (g.xyz[..., 0] >= 0) & (g.xyz[..., 1] >= 0) & (g.xyz[..., 2] >= 0)
            sheets.append((g.xyz[..., ::-1] - lo_zyx[None, None, :], v))
            j += 1
        combos = list(itertools.product(itertools.product((0, 1), repeat=3), itertools.permutations((0, 1, 2))))
        for flips, perm in combos[:: a.every]:
            o = os.path.join(work, f"aug{idx}")
            subprocess.run([a.nwc, "item", a.index, "val", str(idx), o, "--aug", *map(str, flips), *map(str, perm)], check=True, capture_output=True)
            ct, tb, tc, tn, pz, dom, _, _ = wd._apply_3d_aug(f(base, "ct.u8", np.uint8, (S, S, S)), f(base, "band.u8", np.uint8, (S, S, S)),
                                                            f(base, "code.u8", np.uint8, (S, S, S)), f(base, "normal.i8", np.int8, (3, S, S, S)),
                                                            f(base, "pts.f32", np.float32, (-1, 3)), f(base, "pvalid.u8", np.uint8).astype(bool),
                                                            int(info["dominant_axis"]), tuple(map(bool, flips)), perm)
            ls = sd._apply_3d_sym_sheets_only(sheets, S, tuple(map(bool, flips)), perm)
            an, fr, gp, gv = sd._extract_canonical_sheets(ls, side=S, grid_size=49, spacing=5.0, max_sheets=7, min_valid_verts=60, augment=False,
                                                         anchor_jitter_vx=0.0, normal_jitter_deg=0.0, rng=None)
            oinfo = dict(l.split(None, 1) for l in open(os.path.join(o, "info.txt")).read().splitlines())
            out = []
            ok = all([cmp("ct", ct, f(o, "ct.u8", np.uint8, (S, S, S)), out), cmp("band", tb, f(o, "band.u8", np.uint8, (S, S, S)), out),
                      cmp("code", tc, f(o, "code.u8", np.uint8, (S, S, S)), out), cmp("normal", tn, f(o, "normal.i8", np.int8, (3, S, S, S)), out),
                      cmp("pts", pz, f(o, "pts.f32", np.float32, (-1, 3)), out),
                      cmp("anchor", np.stack(an) if an else np.zeros((0, 3), np.float32), f(o, "anchor.f32", np.float32, (-1, 3)), out),
                      cmp("frame", np.stack(fr) if fr else np.zeros((0, 3, 3), np.float32), f(o, "frame.f32", np.float32, (-1, 3, 3)), out),
                      cmp("gt_pts", np.stack(gp) if gp else np.zeros((0, 49, 49, 3), np.float32), f(o, "gtp.f32", np.float32, (-1, 49, 49, 3)), out),
                      cmp("gt_valid", np.stack(gv) if gv else np.zeros((0, 49, 49), bool), f(o, "gtv.u8", np.uint8, (-1, 49, 49)).astype(bool), out),
                      int(oinfo["dominant_axis"]) == dom])
            n += 1
            bad += not ok
            if not ok:
                print(f"val {idx} flips {flips} perm {perm}: DIFFERS\n  " + "\n  ".join(out))
        print(f"val {idx}: {len(combos[:: a.every])} flip/transpose combinations checked")
    print(f"aug: {n - bad}/{n} identical")
    sys.exit(1 if bad else 0)


def upsample_window(xyz, valid, scale, lower, upper, k_fixed=0, reach=196.0):
    """nt_surf_upsample over surface_window's rows and columns (lib/wds_item.c), in numpy's float32"""
    v = valid & np.isfinite(xyz).all(-1) & (xyz >= 0).all(-1)
    inb = v & (xyz >= np.asarray(lower, np.float64) - reach).all(-1) & (xyz <= np.asarray(upper, np.float64) + reach).all(-1)
    if not inb.any():
        return np.zeros((0, 0, 3), np.float32), np.zeros((0, 0), bool)
    rr, cc = np.nonzero(inb)
    R, C = xyz.shape[:2]
    r0, r1, c0, c1 = max(rr.min() - 1, 0), min(rr.max() + 1, R - 1), max(cc.min() - 1, 0), min(cc.max() + 1, C - 1)
    k = k_fixed or (1 if not scale > 0 or scale >= 1 / 3 else int(np.ceil(1.0 / (3.0 * scale))))
    def idx(lo, hi, n):
        I = np.arange((hi - lo) * k + 1)
        Rr, i = lo + I // k, I % k
        last = (Rr == hi) & (hi > lo)
        Rr, i = np.where(last, Rr - 1, Rr), np.where(last, k, i)
        return Rr, i.astype(np.float32) / np.float32(k), np.minimum(Rr + 1, n - 1)
    Ra, u, Rb = idx(r0, r1, R)
    Ca, w, Cb = idx(c0, c1, C)
    u, w = u[:, None, None], w[None, :, None]
    xs = np.where(v[..., None], xyz, np.float32(-1))
    pa, pb, pc, pd = xs[Ra][:, Ca], xs[Rb][:, Ca], xs[Ra][:, Cb], xs[Rb][:, Cb]
    t = pa * (1 - u) * (1 - w) + pb * u * (1 - w) + pc * (1 - u) * w + pd * u * w
    u2, w2 = u[..., 0], w[..., 0]
    ok = (np.where((u2 < 1) & (w2 < 1), v[Ra][:, Ca], True) & np.where((u2 > 0) & (w2 < 1), v[Rb][:, Ca], True)
          & np.where((u2 < 1) & (w2 > 0), v[Ra][:, Cb], True) & np.where((u2 > 0) & (w2 > 0), v[Rb][:, Cb], True))
    return np.where(ok[..., None], t, np.float32(-1)).astype(np.float32), ok


def item_stats(it, S):
    gv = np.asarray(it["gt_valid_33"]).reshape(-1, 49 * 49)
    code = np.asarray(it["code"]).ravel()
    nrm = np.asarray(it["target_normal"]).reshape(3, -1)
    return {"surface sheets": gv.shape[0], "valid vertices / sheet": gv.sum(1).mean() if gv.shape[0] else np.nan,
            "winding sheets": int(it["num_sheets"]), "points": int(np.asarray(it["pts_valid"]).sum()),
            "band > 0": float((np.asarray(it["target_band"]) > 0).mean()), "code 1": float((code == 1).mean()),
            "code 2": float((code == 2).mean()), "code 3": float((code == 3).mean()), "normal known": float((np.abs(nrm).sum(0) > 0).mean()),
            "dominant axis": int(it["dominant_axis"]),
            "anchor to centre": float(np.linalg.norm(np.asarray(it["anchor_zyx"]) - (S - 1) / 2, axis=1).mean()) if gv.shape[0] else np.nan}


def cmd_train(a, wd):
    """The train split, statistically: villa's JointAtlasDataset(index, "train") (unseeded) and nwc's (seeds 1..N) over the
    windows inside one fetched shard (villa reads the shard's voxels as raw u8 from `winding crop`)."""
    import vesuvius.neural_tracing.winding_models.atlas_surface.dataset as sd
    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=True)
    ix = json.load(open(a.index))
    S, SH, P = a.side, 1024, 24 + 8 + 2
    best = {}
    for w in ix["train_windows"]:
        key = (w["scroll_idx"],) + tuple((c - P) // SH for c in w["low_xyz"])
        if all((c - P) // SH == (c + S + P) // SH for c in w["low_xyz"]):
            best.setdefault(key, []).append(w)
    key, wins = max(best.items(), key=lambda kv: len(kv[1]))
    sc = ix["scrolls"][key[0]]
    print(f"train: {len(wins)} windows inside shard x y z {key[1:]} of {sc['scroll']}")
    sub = dict(ix, train_windows=wins, val_windows=[])
    sixp = os.path.join(work, "train_index.json")
    json.dump(sub, open(sixp, "w"))
    raw = os.path.join(work, "shard.u8")
    ox, oy, oz = (c * SH for c in key[1:])
    if not os.path.isfile(raw):
        subprocess.run([a.nwc, "crop", sc["volume"], str(oz), str(oy), str(ox), str(SH), str(SH), str(SH), raw], check=True)
    vox = np.memmap(raw, np.uint8, "r", shape=(SH, SH, SH))
    shape = tuple(json.load(open(os.path.join(sc["volume"], "zarr.json")))["shape"])
    nwc_stats, villa_stats = [], []
    for i in range(a.n):
        o = os.path.join(work, f"t{i}")
        r = subprocess.run([a.nwc, "item", sixp, "train", str(i), o, "--seed", str(1000 + i)], capture_output=True, text=True)
        if r.returncode:
            continue
        f = lambda nm, t, sh=None: np.fromfile(os.path.join(o, nm), t).reshape(sh) if sh else np.fromfile(os.path.join(o, nm), t)
        info = dict(l.split(None, 1) for l in open(os.path.join(o, "info.txt")).read().splitlines())
        nwc_stats.append(item_stats({"gt_valid_33": f("gtv.u8", np.uint8), "code": f("code.u8", np.uint8), "target_normal": f("normal.i8", np.int8),
                                     "num_sheets": info["num_sheets"], "pts_valid": f("pvalid.u8", np.uint8), "target_band": f("band.u8", np.uint8),
                                     "dominant_axis": info["dominant_axis"], "anchor_zyx": f("anchor.f32", np.float32, (-1, 3))}, S))
    cur = {}
    ds = sd.JointAtlasDataset(sub, "train", cache_dir=None, side=S, grid_size=49, spacing=5.0, max_surface_sheets=7, multiview_fraction=0.0,
                              unlabeled_manifest=None, unlabeled_fraction=0.0, pseudo_manifest=None, pseudo_fraction=0.0,
                              anchor_jitter_vx=1.5, normal_jitter_deg=8.0, anchor_center_frac=0.75)

    class Vol:
        def __init__(self):
            self.shape = shape

        def __getitem__(self, sl):
            z, y, x = (s_.start for s_ in sl)
            cur["low"] = (x, y, z)
            ds._patch_cache.clear()
            out = np.zeros((S, S, S), np.uint8)
            zz, yy, xx = z - oz, y - oy, x - ox
            if 0 <= zz and zz + S <= SH and 0 <= yy and yy + S <= SH and 0 <= xx and xx + S <= SH:
                out[:] = vox[zz:zz + S, yy:yy + S, xx:xx + S]
            return out

    vol = Vol()
    ds._get_volume = lambda s_idx: vol
    grids = {}

    def read(path, **kw):
        if path not in grids:
            d = os.path.join(work, "surf", os.path.basename(path))
            if not os.path.isfile(os.path.join(d, "shape.txt")):
                subprocess.run([a.nwc, "dumpsurf", path, d], check=True)
            g = SurfDir(d)
            grids[path] = (g, json.load(open(os.path.join(d, "meta.json")))["scale"][0])
        g, scale = grids[path]
        x, y, z = cur["low"]
        xyz, v = upsample_window(g.xyz, g.valid, scale, (x - 8, y - 8, z - 8), (x + S + 8, y + S + 8, z + S + 8))
        return types.SimpleNamespace(xyz=xyz, valid=v)

    sd.tifxyz.read = read
    for i in range(a.n):
        try:
            villa_stats.append(item_stats(ds[i], S))
        except RuntimeError:
            pass
    print(f"{len(villa_stats)} villa items, {len(nwc_stats)} nwc items (mean, sem)")
    for k in nwc_stats[0]:
        A = np.array([d[k] for d in villa_stats], float)
        B = np.array([d[k] for d in nwc_stats], float)
        A, B = A[np.isfinite(A)], B[np.isfinite(B)]
        if k == "dominant axis":
            print(f"  {k:24s} villa {np.bincount(A.astype(int), minlength=3)}  nwc {np.bincount(B.astype(int), minlength=3)}")
            continue
        sa, sb = A.std() / np.sqrt(max(len(A), 1)), B.std() / np.sqrt(max(len(B), 1))
        z = abs(A.mean() - B.mean()) / max(np.hypot(sa, sb), 1e-12)
        print(f"  {k:24s} villa {A.mean():10.4f} +- {sa:8.4f}   nwc {B.mean():10.4f} +- {sb:8.4f}   |z| {z:4.1f}")


class SurfDir:
    def __init__(self, d):
        r, c = map(int, open(os.path.join(d, "shape.txt")).read().split())
        self.xyz = np.fromfile(os.path.join(d, "xyz.f32"), np.float32).reshape(r, c, 3)
        self.valid = np.fromfile(os.path.join(d, "valid.u8"), np.uint8).reshape(r, c).astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--villa", required=True)
    ap.add_argument("--nwc", required=True)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("index")
    p.add_argument("sheets")
    p.add_argument("work")
    p.add_argument("--side", type=int, default=192)
    p.add_argument("--max-val", type=int, default=300)
    p = sp.add_parser("item")
    p.add_argument("index")
    p.add_argument("work")
    p.add_argument("idx", type=int, nargs="+")
    p.add_argument("--side", type=int, default=192)
    p = sp.add_parser("aug")
    p.add_argument("index")
    p.add_argument("work")
    p.add_argument("idx", type=int, nargs="+")
    p.add_argument("--side", type=int, default=192)
    p.add_argument("--every", type=int, default=1, help="every n-th of the 48 combinations")
    p = sp.add_parser("train")
    p.add_argument("index")
    p.add_argument("work")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--side", type=int, default=192)
    a = ap.parse_args()
    a.nwc = os.path.abspath(a.nwc)
    wd = villa_package(os.path.abspath(a.villa))
    {"index": cmd_index, "item": cmd_item, "aug": cmd_aug, "train": cmd_train}[a.cmd](a, wd)


if __name__ == "__main__":
    main()
