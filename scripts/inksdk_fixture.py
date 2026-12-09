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
    """ink_model_synth on a PyTorch model: every floating tensor of its state dict by name and role"""
    sd = model.state_dict()
    for name, t in sd.items():
        if not t.is_floating_point() or name.endswith(".inv_freqs") or name.endswith(".scales"):
            continue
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
