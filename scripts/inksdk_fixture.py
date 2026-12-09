"""Expected values of lib/ink_test.c: each ink-sdk family's network shrunk (the test's `arch`), its tensors set by the
hash lib/ink.c's ink_model_synth uses, run by the SDK's own code (or the upstream code it runs) in f32 on the CPU, on
synthetic tiles and a synthetic surface volume. Prints the C arrays to paste into the test.

  python inksdk_fixture.py FAMILY --models DIR [--sdk SDKDIR]
"""
import argparse, math, sys, dataclasses
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("family"); ap.add_argument("--models", required=True); ap.add_argument("--sdk", default="/data/inksdk-sdk")
a = ap.parse_args()
sys.path.insert(0, str(Path(a.sdk) / "src"))
import torch
import torch.nn.functional as F
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
from ink_sdk.registry import get_profile
from ink_sdk.contracts import PreparedInput, RunContext, ScalePlan
models = Path(a.models)


def synth(name, i):
    """ink_synth: a hash of the name and the index, in [0, 1)"""
    h = 2166136261
    for c in name.encode():
        h = ((h ^ c) * 16777619) & 0xFFFFFFFF
    x = (h + (i * 2654435761 & 0xFFFFFFFF)) & 0xFFFFFFFF
    x ^= x >> 16; x = (x * 0x45d9f3b) & 0xFFFFFFFF; x ^= x >> 16; x = (x * 0x45d9f3b) & 0xFFFFFFFF; x ^= x >> 16
    return x / 4294967296.0


def synth_array(name, n):
    """vectorised synth over indices 0..n-1"""
    h = 2166136261
    for c in name.encode():
        h = ((h ^ c) * 16777619) & 0xFFFFFFFF
    i = np.arange(n, dtype=np.uint64)
    x = (np.uint64(h) + (i * np.uint64(2654435761) & np.uint64(0xFFFFFFFF))) & np.uint64(0xFFFFFFFF)
    for _ in range(2):
        x ^= x >> np.uint64(16); x = (x * np.uint64(0x45d9f3b)) & np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(16)
    return x.astype(np.float64) / 4294967296.0


def synth_model(model):
    """ink_model_synth on a PyTorch model: every floating tensor of its state dict by name and role (a tensor under several
    names, e.g. vesuvius's ConvDropoutNormReLU conv / all_modules.0, by its first)"""
    sd = model.state_dict()
    seen = set()
    for name, t in sd.items():
        if not t.is_floating_point() or name.endswith(".inv_freqs") or name.endswith(".scales") or t.data_ptr() in seen:
            continue
        seen.add(t.data_ptr())
        n, r = t.numel(), t.dim()
        u = synth_array(name, n); s = 2 * u - 1
        if name.endswith(".running_var"): v = 0.5 + u
        elif name.endswith(".running_mean"): v = 0.2 * s
        elif r >= 2: v = s * math.sqrt(3.0 / (n // t.shape[0]))
        elif r == 1 and name.endswith(".weight"): v = 1 + 0.2 * s
        elif name.endswith(".bias"): v = 0.1 * s
        else: v = 0.5 * s
        t.copy_(torch.from_numpy(v.astype(np.float32)).reshape(t.shape))
    return model


def synth_volume(D, H, W, empty=5):
    """uint8 [D][H][W]: hash values, the first `empty` columns 0 (no CT)"""
    v = np.floor(synth_array("vol", D * H * W) * 256).astype(np.uint8).reshape(D, H, W)
    v[:, :, :empty] = 0
    return v


def emit(name, arr):
    """64 samples at (k n) / 64 + (41 k) % 61 and the mean, as the test reads them"""
    f = np.asarray(arr, np.float64).ravel()
    idx = [(k * f.size) // 64 + (41 * k) % 61 for k in range(64)]
    print(f"static const double {name}[65] = {{" + ", ".join(f"{f[i]:.9g}" for i in idx) + f", {f.mean():.9g}}};")


def prepared(vol, profile):
    return PreparedInput(path=Path("synthetic"), array=vol, pixel_um=(profile.input.scale_um,) * 3, source=Path("synthetic"),
                         scale_plan=ScalePlan(profile.input.scale_um, profile.input.scale_um, "native"))


def tiles(depth, T, n=2):
    return torch.from_numpy(synth_array("x", n * depth * T * T).astype(np.float32).reshape(n, 1, depth, T, T))


def train(name, m, depth, lr, wd, steps=3):
    """the training recipe (train_timesformer_og.py, the v8-in trainer): 0.5 smp DiceLoss(binary) + 0.5
    SoftBCEWithLogitsLoss(smooth_factor 0.25), labels nearest-sampled to the logits, clip_grad_norm_(1.0), AdamW; the losses
    of `steps` steps on the same two tiles (labels: synth("y") > 0.7)"""
    m.train()
    x = tiles(depth, 64)
    lab = torch.from_numpy((synth_array("y", 2 * 64 * 64) > 0.7).astype(np.float32).reshape(2, 1, 64, 64))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    out = []
    with torch.enable_grad():
        for _ in range(steps):
            lg = m(x)
            y = F.interpolate(lab, size=lg.shape[-2:]) if lg.shape[-1] != 64 else lab
            p = lg.sigmoid().view(2, 1, -1); t = y.view(2, 1, -1)
            inter = (p * t).sum(dim=(0, 2)); card = (p + t).sum(dim=(0, 2))
            dice = (1 - (2 * inter / card.clamp_min(1e-7))) * (t.sum(dim=(0, 2)) > 0)
            bce = F.binary_cross_entropy_with_logits(lg, (1 - y) * 0.25 + y * 0.75)
            loss = 0.5 * dice.mean() + 0.5 * bce
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            out.append(loss.item())
    print(f"static const double {name}[{steps}] = {{" + ", ".join(f"{v:.9g}" for v in out) + "};")


torch.manual_seed(0)
with torch.no_grad():
    if a.family == "timesformer":
        from timesformer_pytorch import TimeSformer
        from ink_sdk.adapters import timesformer as TS
        arch = (32, 1, 2, 16)   # dim, depth, heads, dim_head
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = TimeSformer(dim=arch[0], image_size=64, patch_size=16, num_frames=26, num_classes=16,
                                            channels=1, depth=arch[1], heads=arch[2], dim_head=arch[3])
            def forward(self, image):
                return self.backbone(image.permute(0, 2, 1, 3, 4)).reshape(-1, 1, 4, 4)
        m = synth_model(Tiny()).eval()
        y = F.interpolate(m(tiles(26, 64)).sigmoid(), (64, 64), mode="bilinear", align_corners=False)
        emit("TSF_TILES", y)
        profile = get_profile("timesformer@gp-scroll1")
        vol = synth_volume(28, 80, 96)
        raw = TS.TimeSformerAdapter(lambda c, d, p: m).run(prepared(vol, profile), profile,
                                                            RunContext(device="cpu", models_dir=models, amp="fp32", batch=4))
        emit("TSF_MAP", raw.maps["reverse"])
        train("TSF_TRAIN", m, 26, 1e-3, 0.01)
    elif a.family == "v8in":
        sys.path.insert(0, str(models / "ink-8um-v8in"))
        from ink8um.modeling import InkDetector, ResNet3DEncoder, Decoder2D
        from ink8um.inference import predict_stack
        m = InkDetector(input_upsample_depth=24, input_upsample_hw=64)
        m.backbone = ResNet3DEncoder(layers=(1, 1, 1, 1), block_inplanes=(4, 8, 16, 32))
        m.decoder = Decoder2D(encoder_dims=m.backbone.out_channels)
        m = synth_model(m).eval()
        y = m(tiles(24, 64)).sigmoid()
        emit("V8IN_TILES", F.interpolate(y, size=(64, 64), mode="bilinear"))
        vol = synth_volume(26, 100, 120)
        stack = np.stack([np.clip(vol[i], 0, 200) for i in range(1, 25)], axis=2)
        for rev in (False, True):
            emit("V8IN_MAP_" + ("R" if rev else "F"), predict_stack(m, stack, reverse=rev, stride=21, batch_size=4, num_workers=0, device="cpu"))
        train("V8IN_TRAIN", m, 24, 1e-3, 1e-6)
    elif a.family == "ink9um":
        # villa's make_model on a shrunk config (lib/ink_ink9um_test.c's arch {stem 4, 3 stages, 4 8 8, blocks 1 2 1}), saved as
        # a repo-training payload and run by villa's infer.py as the adapter runs it (CPU, so f32)
        import os, subprocess, tempfile
        villa = Path(os.environ.get("VILLA", "/data/inksdk-villa"))
        sys.path[:0] = [str(villa / "vesuvius" / "src"), str(villa / "ink-detection")]
        from koine_machines.models.make_model import make_model
        from koine_machines.inference.infer import normalize_training_config_for_inference
        from ink_sdk.io import write_zarr
        from ink_sdk.adapters.ink9um import _read_map
        cfg = {"model_type": "vesuvius_unet_3d_stem_2d", "mode": "flat", "crop_size": [17, 128, 128], "in_channels": 1,
               "image_normalization": {"mode": "robust_mad", "percentile_lower": 1.0, "percentile_upper": 99.0},
               "model_config": {"autoconfigure": True, "basic_encoder_block": "BasicBlockD", "basic_decoder_block": "ConvBlock",
                                "stem_channels": 4, "z_projection_mode": "none", "features_per_stage": [4, 8, 8],
                                "n_blocks_per_stage": [1, 2, 1], "n_conv_per_stage_decoder": [1, 1],
                                "strides": [[1, 1], [2, 2], [2, 2]], "pool_op_kernel_sizes": [[1, 1], [2, 2], [2, 2]]},
               "targets": {"ink": {"activation": "none", "out_channels": 1, "z_projection_mode": "none"}}}
        m = synth_model(make_model(normalize_training_config_for_inference(cfg))).eval()
        emit("INK9_TILES", m(tiles(17, 128))["ink"].sigmoid())
        work = Path(tempfile.mkdtemp(prefix="inksdk9fx-"))
        torch.save({"model": m.state_dict(), "config": cfg, "step": 0}, work / "tiny.pth")
        vol = synth_volume(19, 100, 300)
        vol[:, :, 172:] = 0   # the last patch column has no scan: skipped, its own pixels 0
        write_zarr(work / "v.zarr", vol, overwrite=True)
        env = dict(os.environ, PYTHONPATH=f"{villa / 'ink-detection'}:{villa / 'vesuvius' / 'src'}", CUDA_VISIBLE_DEVICES="")
        subprocess.run([sys.executable, "-m", "koine_machines.inference.infer", str(work / "v.zarr"), str(work / "tiny.pth"),
                        str(work / "ink.tif"), "--overlap", "0.5", "--blend-mode", "hann", "--direction", "both", "--batch-size",
                        "1", "--amp-dtype", "bf16", "--no-compile", "--num-workers", "0"], check=True, env=env, capture_output=True)
        emit("INK9_MAP_F", _read_map(work / "ink.tif"))
        emit("INK9_MAP_R", _read_map(work / "ink_reverse.tif"))
        # training (train.py's step, fp32, constant lr): its loss (create_loss_from_config), clip_grad_norm_, vesuvius
        # create_optimizer; 3 steps on the 2 tiles, labels synth("y") > 0.5, supervised where synth("mask") > 0.2
        from koine_machines.training.loss.losses import create_loss_from_config
        from vesuvius.models.training.optimizers import create_optimizer
        tc = dict(cfg, optimizer="sgd", learning_rate=0.01, weight_decay=3e-5, grad_clip=1.0,
                  loss={"bce_label_smoothing": 0.5, "dice_label_smoothing": 0.0})
        loss_fn = create_loss_from_config(tc)
        opt = create_optimizer({"name": "sgd", "learning_rate": 0.01, "weight_decay": 3e-5, "betas": (0.9, 0.999), "momentum": 0.99,
                                "nesterov": True}, m)
        x = tiles(17, 128)
        y = torch.from_numpy((synth_array("y", 2 * 128 * 128) > 0.5).astype(np.float32).reshape(2, 1, 128, 128))
        mk = torch.from_numpy((synth_array("mask", 2 * 128 * 128) > 0.2).astype(np.float32).reshape(2, 1, 128, 128))
        losses = []
        with torch.enable_grad():
            m.train()
            for _ in range(3):
                l = loss_fn(m(x)["ink"].float(), torch.cat([y, 1 - mk], dim=1))
                l = l[0] if isinstance(l, tuple) else l
                losses.append(float(l))
                l.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
        m.eval()
        print("static const double INK9_TRAIN_LOSS[3] = {" + ", ".join(f"{v:.9g}" for v in losses) + "};")
        emit("INK9_TRAIN_TILES", m(x)["ink"].sigmoid())
    elif a.family == "studio":
        from ink_sdk.adapters import studio as ST
        sys.path.insert(0, str(Path(a.sdk) / "src/ink_sdk/_vendor/studio"))
        import model as SM
        from torch import nn
        w, cnt, dc = (4, 8, 8, 16, 16), (1, 1, 1, 1, 1), (1, 1, 1, 1)   # the test's arch
        m = SM.DeepResidualUNet(deeper=False)
        m.stem = nn.Conv3d(1, w[0], 3, padding=1, bias=False)
        m.enc = nn.ModuleList([nn.Sequential(*[SM.ResidualBlock(c, 0) for _ in range(n)]) for c, n in zip(w, cnt)])
        m.down = nn.ModuleList([nn.Sequential(SM.norm(w[i]), nn.SiLU(), nn.Conv3d(w[i], w[i + 1], 3, stride=(1 if i == 0 else 2, 2, 2),
                                padding=1, bias=False)) for i in range(4)])
        m.up = nn.ModuleList([nn.Conv3d(w[i + 1], w[i], 1, bias=False) for i in range(3, -1, -1)])
        m.fuse = nn.ModuleList([nn.Sequential(SM.norm(w[i] * 2), nn.SiLU(), nn.Conv3d(w[i] * 2, w[i], 1, bias=False)) for i in range(3, -1, -1)])
        m.dec = nn.ModuleList([nn.Sequential(*[SM.ResidualBlock(w[i], 0) for _ in range(n)]) for i, n in zip(range(3, -1, -1), dc)])
        m.head = nn.Sequential(SM.norm(w[0]), nn.SiLU(), nn.Conv3d(w[0], 1, 1))
        m = synth_model(m).eval()
        emit("STUDIO_TILES", m(tiles(16, 128)).sigmoid())
        profile = get_profile("studio@softloss-20261023")
        vol = synth_volume(18, 150, 170)
        raw = ST.StudioAdapter(lambda c, d: m).run(prepared(vol, profile), profile,
                                                    RunContext(device="cpu", models_dir=models, amp="fp32", batch=4, workdir=Path("/tmp")))
        emit("STUDIO_MAP_F", raw.maps["forward"]); emit("STUDIO_MAP_R", raw.maps["reverse"])
        # three AdamW steps of the soft-loss recipe (train_softloss.py soft_terms, clip 1.0; Dropout3d off: eval mode)
        sys.path.insert(0, "/data/inksdk-studio-src/repo/studio-softloss-20261023")
        x = tiles(16, 128); lab = torch.from_numpy(np.floor(synth_array("y", 2 * 128 * 128) * 3).astype(np.uint8).reshape(2, 1, 128, 128))
        z0 = m(x)  # [2][1][128][128]
        def soft_terms(logits, categorical, SMOOTH=.25):   # train_softloss.py, verbatim
            z = logits[..., 16:112, 16:112].float(); state = categorical[..., 16:112, 16:112]
            y = (state == 2).float(); m_ = (state > 0).float(); axes = (1, 2, 3)
            count = m_.sum(axes); active = count > 0
            target = y * (1 - SMOOTH) + (1 - y) * SMOOTH
            bce = (m_ * F.binary_cross_entropy_with_logits(z, target, reduction='none')).sum(axes) / count.clamp_min(1)
            p = z.sigmoid(); mp = m_ * p; my = m_ * y
            positives = my.sum()
            dice_batch = (1 - 2 * (mp * y).sum() / (mp.sum() + positives).clamp_min(1e-7)) * (positives > 0)
            return .5 * (bce * active).sum() + .5 * dice_batch * active.sum(), active
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=.01)
        losses = []
        with torch.enable_grad():
            for _ in range(3):
                opt.zero_grad()
                ls, act = soft_terms(m(x), lab); loss = ls / act.sum()
                loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); losses.append(float(loss))
        print("static const double STUDIO_TRAIN[3] = {" + ", ".join(f"{v:.9g}" for v in losses) + "};")
    elif a.family == "canonical2um":
        from ink_sdk._vendor.canonical.model_resnet3d_3d_decoder import RegressionModel, Decoder3DUNet
        from ink_sdk._vendor.canonical.models.resnetall import ResNet, Bottleneck
        from ink_sdk.adapters import canonical2um as CA
        m = RegressionModel(with_norm=True)   # arch {1, 1, 1, 1, 4, 8}
        m.backbone = ResNet(Bottleneck, [1, 1, 1, 1], [4, 8, 16, 32], n_input_channels=1, forward_features=True, n_classes=3)
        m.decoder = Decoder3DUNet(encoder_dims=(16, 32, 64, 128), decoder_dims=(8, 16, 32, 64))
        m = synth_model(m).eval()
        y = F.interpolate(m(tiles(62, 256)).sigmoid(), (256, 256), mode="bilinear", align_corners=False)
        emit("CANON_TILES", y)
        profile = get_profile("canonical_2um@r152-3ddec-v2-l5-epoch13")
        vol = synth_volume(64, 256, 300)
        raw = CA.Canonical2umAdapter(lambda c, d, f: m).run(prepared(vol, profile), profile,
                                                             RunContext(device="cpu", models_dir=models, batch=2))
        emit("CANON_MAP", raw.maps["forward"])
    elif a.family == "hecate":
        from ink_sdk._vendor import hecate as HV
        from ink_sdk.adapters import hecate as HA
        for um, patch, tag, vol in ((2.4, (64, 256, 256), "24", synth_volume(66, 256, 300)), (9.6, (16, 64, 64), "96", synth_volume(18, 100, 120))):
            m = HV.Hecate(patch, um)   # arch {1, 1, 1, 1, 4, 8}
            c = m.canonical
            c.backbone = HV.ResNet(HV.Bottleneck, [1, 1, 1, 1], [4, 8, 16, 32], n_input_channels=1, forward_features=True, n_classes=3)
            c.decoder = HV.Decoder3DUNet(encoder_dims=(16, 32, 64, 128), decoder_dims=(8, 16, 32, 64), deep_supervision=False)
            c.backbone.maxpool = HV.SpatialMaxPool3d()
            if m.xy_stride == 1:
                c.backbone.conv1 = torch.nn.Conv3d(1, 4, 3, padding=1, bias=False)
                c.backbone.maxpool = torch.nn.Identity()
            m = synth_model(m).eval()
            x = tiles(patch[0], patch[1])
            y = torch.sigmoid(m(x, (x > 0).any(2, keepdim=True).expand(-1, 1, patch[0], -1, -1)))
            emit(f"HECATE{tag}_TILES", y)
            profile = get_profile(f"hecate@{um}um")
            profile = profile.model_copy(update={"execution": profile.execution.model_copy(update={"direction": "both"})})
            raw = HA.HecateAdapter(lambda c, d: m).run(prepared(vol, profile), profile, RunContext(device="cpu", models_dir=models))
            emit(f"HECATE{tag}_MAP_F", raw.maps["forward"])
            emit(f"HECATE{tag}_MAP_R", raw.maps["reverse"])
    else:
        raise SystemExit(f"no fixture for {a.family}")
