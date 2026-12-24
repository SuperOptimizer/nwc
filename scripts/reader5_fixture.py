"""Expected values of lib/ink_reader5_test.c: Reader V5 (https://github.com/DomRusso2/reader-v5 at 6b9b3d2, its own code) with
the widths of the test's arch and 64^2 tiles, its tensors set by lib/ink.c's ink_model_synth hash, run in f32 on the CPU: two
synthetic tiles; both layer orders of a synthetic volume (maps and focus offsets) whose rows are fewer than a tile; the scores of
the two layer orders. Prints the C arrays.

  python scripts/reader5_fixture.py READER-V5/src
"""
import math
import sys
import numpy as np
import torch
from torch import nn

sys.path.insert(0, sys.argv[1])
from reader_v5 import infer, network as net

VOL, FLAT, T = (8, 16, 24, 32, 32, 48), (8, 8, 16, 16, 16, 16), 64


def synth_array(name, n):
    """ink_synth over indices 0..n-1 (scripts/inksdk_fixture.py)"""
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
    """ink_model_synth (scripts/inksdk_fixture.py synth_model)"""
    for name, t in model.state_dict().items():
        n, r = t.numel(), t.dim()
        s = 2 * synth_array(name, n) - 1
        if r >= 2: v = s * math.sqrt(3.0 / (n // t.shape[0]))
        elif r == 1 and name.endswith(".weight"): v = 1 + 0.2 * s
        elif name.endswith(".bias"): v = 0.1 * s
        else: v = 0.5 * s
        t.copy_(torch.from_numpy(v.astype(np.float32)).reshape(t.shape))
    return model


def flat_init(self):   # _UNet2D.__init__ with the test's widths
    nn.Module.__init__(self)
    self.shared_encoder, self.shared_decoder = net._Encoder2D(FLAT), net._Decoder2D(FLAT)
    self.task_heads = nn.ModuleDict({"ink": nn.Conv2d(FLAT[0], 1, 1)})


def show(name, y):
    y = np.asarray(y, np.float64).ravel()
    v = [y[(k * y.size) // 32 + (41 * k) % 61] for k in range(32)] + [y.mean()]
    print(f"static const double {name}[33] = {{" + ", ".join(f"{a:.8g}" for a in v) + "};")


net._UNet2D.__init__ = flat_init
infer.TILE = T
m = net.ReaderV5()
m.volumetric = net.VolumetricReader(VOL)
m = synth_model(m).eval()
with torch.no_grad():
    x = torch.from_numpy(synth_array("x", 2 * 21 * T * T).astype(np.float32).reshape(2, 1, 21, T, T))
    show("TILES", torch.sigmoid(m(x)[0]))
    D, H, W = 22, 50, 150
    vol = np.floor(synth_array("vol", D * H * W) * 256).astype(np.uint8).reshape(D, H, W)
    vol[:, :, :70] = 0   # no scan: the first windows are skipped
    for k, rev in (("FWD", False), ("REV", True)):
        ink, dz = infer.read_slab(m, vol, reverse=rev, batch_size=2, device="cpu")
        show(k, ink), show(k + "_DZ", dz)
    print("static const double SIDE[2] = {%.8g, %.8g};" % infer.find_direction(m, vol, device="cpu")[1:])
