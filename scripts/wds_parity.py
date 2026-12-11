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
    a = ap.parse_args()
    a.nwc = os.path.abspath(a.nwc)
    wd = villa_package(os.path.abspath(a.villa))
    {"index": cmd_index, "item": cmd_item}[a.cmd](a, wd)


if __name__ == "__main__":
    main()
