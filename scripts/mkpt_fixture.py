"""Writes the torch checkpoint fixture of nwc's pt_load test (src/ptload_test.c embeds its bytes).

python mkpt_fixture.py t.pt; xxd -i t.pt
"""
import collections
import sys

import torch

a = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 4 - 0.5
m = collections.OrderedDict()
m["_orig_mod.lin.weight"] = a
m["_orig_mod.lin.t"] = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()  # non-contiguous [4][3]
m["_orig_mod.half"] = torch.tensor([1.5, -2.25, 65504.0], dtype=torch.float16)
m["_orig_mod.bf"] = torch.tensor([[0.5, -3.0]], dtype=torch.bfloat16)
m["_orig_mod.dbl"] = torch.tensor([1e-3], dtype=torch.float64)
m["_orig_mod.shared"] = a[1]  # a view into lin.weight's storage at offset 3
m["_orig_mod.count"] = torch.tensor([3], dtype=torch.int64)
ema = {"lin.weight": a * 2}
torch.save({"model": m, "ema": ema, "step": 7, "cfg": {"lr": 1e-3, "name": "x", "tup": (1, 2.5, None, True)}}, sys.argv[1])
