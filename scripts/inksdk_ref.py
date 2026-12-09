"""The PyTorch reference of examples/inksdk.c: one LimeGS/ink-sdk profile on a prepared surface volume, by the SDK's own
adapter code (or the upstream code it runs), its maps written as float32 [H][W] for `inksdk run --ref`.

  python inksdk_ref.py PROFILE VOL.u8 D H W OUTDIR --models DIR [--sdk SDKDIR] [--amp native|fp32] [--device cuda|cpu]
                       [--dir f|r|b] [--tiles N] [--bench N] [--compile]

--amp fp32: no autocast and no TF32 (the f32 reference); native: the precision the SDK runs the profile at.
--tiles N: also the first N tiles the net sees (prepared input) and its per-pixel probabilities, as tiles_x.f32 / tiles_y.f32.
--bench N: time the pipeline N more times (fastest; with --compile, torch.compile'd).
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("profile"); ap.add_argument("vol"); ap.add_argument("D", type=int); ap.add_argument("H", type=int)
ap.add_argument("W", type=int); ap.add_argument("out")
ap.add_argument("--models", required=True); ap.add_argument("--sdk", default="/data/inksdk-sdk")
ap.add_argument("--amp", default="native"); ap.add_argument("--device", default="cuda"); ap.add_argument("--dir", default=None)
ap.add_argument("--tiles", type=int, default=0); ap.add_argument("--bench", type=int, default=0)
ap.add_argument("--compile", action="store_true"); ap.add_argument("--batch", type=int, default=None)
a = ap.parse_args()
sys.path.insert(0, str(Path(a.sdk) / "src"))
import torch
import torch.nn.functional as F
from ink_sdk.registry import get_profile
from ink_sdk.contracts import PreparedInput, RunContext
from ink_sdk.contracts import ScalePlan
import dataclasses

os.makedirs(a.out, exist_ok=True)
vol = np.fromfile(a.vol, np.uint8).reshape(a.D, a.H, a.W)
profile = get_profile(a.profile)
if a.dir:
    d = {"f": "forward", "r": "reverse", "b": "both"}[a.dir]
    profile = profile.model_copy(update={"execution": profile.execution.model_copy(update={"direction": d})})
fp32 = a.amp == "fp32"
if fp32:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _ac = torch.autocast
    class _noac(_ac):   # autocast disabled: the f32 reference
        def __init__(self, *args, **kw):
            kw["enabled"] = False
            super().__init__(*args, **kw)
    torch.autocast = _noac
models = Path(a.models)
fam = profile.adapter
tiles_x, tiles_y = [], []

def hook(post):
    """wraps a model's forward to keep the first tiles' inputs and per-pixel probabilities"""
    def wrap(model):
        f = model.forward
        def fwd(x, *args, **kw):
            y = f(x, *args, **kw)
            n = sum(t.shape[0] for t in tiles_x)
            if n < a.tiles:
                tiles_x.append(x.detach().float().reshape(x.shape[0], -1).cpu().numpy())
                tiles_y.append(post(y).detach().float().reshape(y.shape[0], -1).cpu().numpy())
            return y
        model.forward = fwd
        return model
    return wrap

def compiled(model):
    return torch.compile(model) if a.compile else model

def prepared_input():
    return PreparedInput(path=Path(a.vol), array=vol, pixel_um=(profile.input.scale_um,) * 3, source=Path(a.vol),
                         scale_plan=ScalePlan(profile.input.scale_um, profile.input.scale_um, "native"))

def run():
    maps = {}
    if fam == "timesformer":
        from ink_sdk.adapters import timesformer as T
        def factory(ckpt, device, prof):
            m = T._default_model_factory(ckpt, device, prof)
            if a.tiles:
                hook(lambda y: F.interpolate(y.float().sigmoid(), (64, 64), mode="bilinear", align_corners=False))(m)
            return compiled(m)
        prepared = PreparedInput(path=Path(a.vol), array=vol, pixel_um=(profile.input.scale_um,) * 3, source=Path(a.vol),
                                 scale_plan=ScalePlan(profile.input.scale_um, profile.input.scale_um, "native"))
        ctx = RunContext(device=a.device, models_dir=models, batch=a.batch, amp="fp32")
        raw = T.TimeSformerAdapter(factory).run(prepared, profile, ctx)
        maps = raw.maps
    elif fam == "v8in":
        ck = profile.checkpoint_path(models)
        sys.path.insert(0, str(models / "ink-8um-v8in"))
        from ink8um import InkDetector, predict_stack
        model = InkDetector.from_pretrained(str(ck.parent))
        if a.tiles:
            hook(lambda y: y.float().sigmoid())(model)
        model = compiled(model)
        n = vol.shape[0]; start = max(0, (n - 24) // 2)
        stack = np.stack([np.clip(vol[i], 0, model.clip_max if hasattr(model, "clip_max") else 200).astype(np.uint8)
                          for i in range(start, start + 24)], axis=2)
        dirs = {"forward": [False], "reverse": [True], "both": [False, True]}[profile.execution.direction]
        for rev in dirs:
            maps["reverse" if rev else "forward"] = predict_stack(model, stack, reverse=rev, stride=profile.input.stride,
                batch_size=a.batch or profile.execution.batch, num_workers=0, device=a.device)
    elif fam == "ink9um":
        # the adapter's command (ScrollPrize/villa koine_machines.inference.infer) run in this process, so the model can be
        # hooked / compiled; the interpreter needs vesuvius importable (VILLA=/path/to/villa; vesuvius/src on sys.path)
        import tempfile
        villa = Path(os.environ.get("VILLA", "/data/inksdk-villa"))
        for p in (villa / "vesuvius" / "src", villa / "ink-detection"):
            if str(p) not in sys.path: sys.path.insert(0, str(p))
        import koine_machines.inference.infer as I
        from ink_sdk.io import write_zarr
        from ink_sdk.adapters.ink9um import _read_map
        if not hasattr(I, "_nwc_build"):
            I._nwc_build = I.build_repo_training_model_bundle
            def build(payload, path):
                b = I._nwc_build(payload, path)
                if a.tiles:
                    hook(lambda y: y.float().sigmoid())(b.model)
                b.model = compiled(b.model)
                return b
            I.build_repo_training_model_bundle = build
        work = Path(tempfile.mkdtemp(prefix="inksdk9-", dir=a.out))
        write_zarr(work / "prepared.zarr", vol, attrs={"pixel_um": [profile.input.scale_um] * 3}, overwrite=True)
        args = [str(work / "prepared.zarr"), str(profile.checkpoint_path(models)), str(work / "ink.tif"),
                "--overlap", str(profile.input.overlap), "--blend-mode", str(profile.execution.blend),
                "--direction", str(profile.execution.direction), "--batch-size", str(a.batch or profile.execution.batch),
                "--amp-dtype", "default" if fp32 else str(profile.execution.amp), "--no-compile", "--num-workers", "0"]
        if a.device == "cpu": os.environ["CUDA_VISIBLE_DEVICES"] = ""
        if I.main(args) not in (0, None): raise SystemExit("infer failed")
        d = profile.execution.direction
        if d in ("forward", "both"): maps["forward"] = _read_map(work / "ink.tif")
        if d == "both": maps["reverse"] = _read_map(work / "ink_reverse.tif")
        if d == "reverse": maps["reverse"] = _read_map(work / "ink.tif")
        import shutil; shutil.rmtree(work)
    elif fam == "studio":
        from ink_sdk.adapters import studio as S
        def factory(ckpt, device):
            m = S._default_model_factory(ckpt, device)
            if a.tiles:
                hook(lambda y: y.float().sigmoid())(m)
            return compiled(m)
        prepared = PreparedInput(path=Path(a.vol), array=vol, pixel_um=(profile.input.scale_um,) * 3, source=Path(a.vol),
                                 scale_plan=ScalePlan(profile.input.scale_um, profile.input.scale_um, "native"))
        ctx = RunContext(device=a.device, models_dir=models, batch=a.batch, amp="fp32" if fp32 else None, workdir=Path(a.out))
        maps = S.StudioAdapter(factory).run(prepared, profile, ctx).maps
    elif fam == "canonical2um":
        from ink_sdk.adapters import canonical2um as CA
        def factory(ckpt, device, frames):
            m = CA._default_model_factory(ckpt, device, frames)
            if a.tiles:
                T = profile.input.tile
                hook(lambda y: F.interpolate(y.float().sigmoid(), (T, T), mode="bilinear", align_corners=False))(m)
            if a.compile:
                m.forward = torch.compile(m.forward)
            return m
        ctx = RunContext(device=a.device, models_dir=models, batch=a.batch)
        maps = CA.Canonical2umAdapter(factory).run(prepared_input(), profile, ctx).maps
    elif fam == "hecate":
        from ink_sdk.adapters import hecate as HA
        def factory(ckpt, device):
            m = HA._default_model_factory(ckpt, device)
            if a.tiles:
                hook(lambda y: y.float().sigmoid())(m)
            if a.compile:
                m.forward = torch.compile(m.forward)
            return m
        ctx = RunContext(device=a.device, models_dir=models, batch=a.batch)
        maps = HA.HecateAdapter(factory).run(prepared_input(), profile, ctx).maps
    else:
        raise SystemExit(f"no reference for {fam}")
    return maps

t0 = time.time(); maps = run(); t1 = time.time()
print(f"ref: {a.profile} {a.amp} {a.device}: {t1 - t0:.2f} s", flush=True)
for k, v in maps.items():
    np.ascontiguousarray(v, np.float32).tofile(f"{a.out}/{k}.f32")
    print(f"ref: {k} mean {float(np.mean(v)):.4f} max {float(np.max(v)):.4f}")
if a.tiles:
    np.concatenate(tiles_x)[:a.tiles].astype(np.float32).tofile(f"{a.out}/tiles_x.f32")
    np.concatenate(tiles_y)[:a.tiles].astype(np.float32).tofile(f"{a.out}/tiles_y.f32")
    a.tiles = 0
best = 1e30
for _ in range(a.bench):
    if a.device.startswith("cuda"): torch.cuda.synchronize()
    t = time.time(); run()
    if a.device.startswith("cuda"): torch.cuda.synchronize()
    best = min(best, time.time() - t)
if a.bench:
    print(f"ref: bench {a.profile} {a.amp}{' compile' if a.compile else ''}: fastest of {a.bench} {best:.3f} s")
