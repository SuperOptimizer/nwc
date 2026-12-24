"""Expected values of lib/ink_gambiarra_test.c: scrollprize/ink_paris4_3d_4.8um_gambiarra's network (villa NetworkFromConfig
"unet", as ufsm's tests/gambiarra_ref.py rebuilt it with the state-dict names) shrunk to features 4 8 8 8 8 (the test's arch),
its tensors set by lib/ink.c's ink_model_synth hash, run in f32 on the CPU on two synthetic 64^3 tiles; the tile value is the
mean over the 9 central layers of the voxel probabilities (lib/ink_gambiarra.c forward). Prints the C array.
With dino3d: scrollprize/ink_3d_dino_guided's (a stem, seven stages; features 4 8 8 8 8 8 8), two 128^3 tiles, the 17 central
layers: lib/ink_dino3d_test.c's.

  python scripts/gambiarra_fixture.py [dino3d]
"""
import sys
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DINO = sys.argv[1:] == ["dino3d"]
FEAT, NBLK = ([4] + 6 * [8], [1, 3, 4, 6, 6, 6, 6]) if DINO else ([4, 8, 8, 8, 8], [1, 2, 2, 2, 2])
NS, T, BAND, NAME = len(FEAT), 128 if DINO else 64, 8 if DINO else 4, "DINO" if DINO else "GAMB"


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


class CNR(nn.Module):
    def __init__(self, ci, co, k, s, bias, act):
        super().__init__()
        self.conv = nn.Conv3d(ci, co, k, s, (k - 1) // 2, bias=bias)
        self.norm = nn.InstanceNorm3d(co, eps=1e-5, affine=True)
        self.act = act

    def forward(self, x):
        x = self.norm(self.conv(x))
        return F.leaky_relu(x, 0.01) if self.act else x


class BlockD(nn.Module):
    def __init__(self, ci, co, s):
        super().__init__()
        self.conv1 = CNR(ci, co, 3, s, True, True)
        self.conv2 = CNR(co, co, 3, 1, True, False)
        ops = ([nn.AvgPool3d(s, s)] if s != 1 else []) + ([CNR(ci, co, 1, 1, False, False)] if ci != co else [])
        self.skip = nn.Sequential(*ops) if ops else None

    def forward(self, x):
        r = self.skip(x) if self.skip is not None else x
        return F.leaky_relu(self.conv2(self.conv1(x)) + r, 0.01)


class Stage(nn.Module):
    def __init__(self, ci, co, n, s):
        super().__init__()
        self.blocks = nn.Sequential(*[BlockD(ci if i == 0 else co, co, s if i == 0 else 1) for i in range(n)])

    def forward(self, x):
        return self.blocks(x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        st, ci = [], 1
        if DINO:
            self.stem, ci = nn.Module(), FEAT[0]
            self.stem.convs = nn.Sequential(CNR(1, FEAT[0], 3, 1, True, True))
        for s in range(NS):
            st.append(Stage(ci, FEAT[s], NBLK[s], 1 if s == 0 else 2))
            ci = FEAT[s]
        self.stages = nn.Sequential(*st)


class DecStage(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.convs = nn.Sequential(CNR(ci, co, 3, 1, True, True))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.transpconvs = nn.ModuleList([nn.ConvTranspose3d(FEAT[-s], FEAT[-(s + 1)], 2, 2) for s in range(1, NS)])
        self.stages = nn.ModuleList([DecStage(2 * FEAT[-(s + 1)], FEAT[-(s + 1)]) for s in range(1, NS)])


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_encoder = Encoder()
        self.shared_decoder = Decoder()
        self.task_heads = nn.ModuleDict({"ink": nn.Conv3d(FEAT[0], 1, 1)})

    def forward(self, x):
        skips = []
        if DINO:
            x = self.shared_encoder.stem.convs(x)
        for s in self.shared_encoder.stages:
            x = s(x)
            skips.append(x)
        x = skips[-1]
        for i in range(NS - 1):
            x = torch.cat((self.shared_decoder.transpconvs[i](x), skips[-(i + 2)]), 1)
            x = self.shared_decoder.stages[i].convs(x)
        return self.task_heads["ink"](x)


def synth_model(model):
    """ink_model_synth (scripts/inksdk_fixture.py synth_model)"""
    for name, t in model.state_dict().items():
        if not t.is_floating_point():
            continue
        n, r = t.numel(), t.dim()
        u = synth_array(name, n); s = 2 * u - 1
        if r >= 2: v = s * math.sqrt(3.0 / (n // t.shape[0]))
        elif r == 1 and name.endswith(".weight"): v = 1 + 0.2 * s
        elif name.endswith(".bias"): v = 0.1 * s
        else: v = 0.5 * s
        t.copy_(torch.from_numpy(v.astype(np.float32)).reshape(t.shape))
    return model


m = synth_model(Net()).eval()
x = torch.from_numpy(synth_array("x", 2 * T ** 3).astype(np.float32).reshape(2, 1, T, T, T))
with torch.no_grad():
    y = torch.sigmoid(m(x))[:, 0, T // 2 - BAND:T // 2 + BAND + 1].mean(1).numpy().astype(np.float64).ravel()
idx = [(k * y.size) // 64 + (41 * k) % 61 for k in range(64)]
print(f"static const double {NAME}_TILES[65] = {{" + ", ".join(f"{y[i]:.9g}" for i in idx) + f", {y.mean():.9g}}};")
