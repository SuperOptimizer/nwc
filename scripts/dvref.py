# scripts/dvref.py OUT [SIZE] [SEED]: the upstream DINOVOL teacher backbone (scrollprize dinovol_8um_ps192_102126) on a random
# uint8 SIZE^3 crop, robust-normalised, CPU f32, eval mode: ct.u8 and the intermediate outputs as raw f32 in OUT, the reference
# examples/megadv.c ref compares against. Needs torch, timm, einops and a ScrollPrize/dinovol checkout (DINOVOL_SRC).
import sys, os, numpy as np, torch
sys.path.insert(0, os.environ.get("DINOVOL_SRC", "/data/mega/dinovol-src"))
from dinovol_2.model.model import DinoVitStudentTeacher
from dinovol_2.dataset.normalization import normalize_robust
out = sys.argv[1]; S = int(sys.argv[2]) if len(sys.argv) > 2 else 64; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
os.makedirs(out, exist_ok=True)
ck = torch.load(os.environ.get("DINOVOL_CKPT", "/data/mega/hf/dinovol_8um_ps192_102126/teacher_step_640000.pt"), map_location="cpu", weights_only=False, mmap=True)
cfg = ck["config"]["model"]
bb = DinoVitStudentTeacher._build_backbone(cfg)
# the public PatchEmbedDeeper derives log2(patch) stages from the patch size; this checkpoint was trained with explicit
# deeper_embed_stage_channels / strides / depth_per_level (4 stages, the first at stride 1): rebuild the stages to match
import torch.nn as nn
from dinovol_2.model.patch_encode_decode import StackedConvBlocks, StackedResidualBlocks, BasicBlockD, LayerNormNd
dp = bb.down_projection
chs, sts, dps = cfg["deeper_embed_stage_channels"], cfg["deeper_embed_stage_strides"], cfg["deeper_embed_depth_per_level"]
dp.stages = nn.ModuleList()
dp.stem = StackedConvBlocks(1, nn.Conv3d, 1, cfg["deeper_embed_stem_channels"], [3, 3, 3], 1, padding_mode="reflect", conv_bias=True,
    norm_op=LayerNormNd, norm_op_kwargs={"eps": 1e-5}, dropout_op=None, dropout_op_kwargs=None, nonlin=nn.ReLU, nonlin_kwargs={"inplace": True})
cin = cfg["deeper_embed_stem_channels"]
for c, s_, d in zip(chs, sts, dps):
    dp.stages.append(StackedResidualBlocks(n_blocks=d, conv_op=nn.Conv3d, input_channels=cin, output_channels=c, kernel_size=[3, 3, 3],
        initial_stride=s_, padding_mode="reflect", conv_bias=False, norm_op=LayerNormNd, norm_op_kwargs={"eps": 1e-5},
        dropout_op=None, dropout_op_kwargs=None, nonlin=nn.ReLU, nonlin_kwargs={"inplace": True}, block=BasicBlockD))
    cin = c
dp.final_proj = nn.Conv3d(cin, cfg["embed_dim"], 1)
sd = {k[len("teacher.backbone."):]: v for k, v in ck["teacher"].items() if k.startswith("teacher.backbone.")} if any(k.startswith("teacher.") for k in ck["teacher"]) else \
     {k[len("backbone."):]: v for k, v in ck["teacher"].items() if k.startswith("backbone.")}
miss = bb.load_state_dict(sd, strict=False)
print("missing", miss.missing_keys, "unexpected", miss.unexpected_keys)
assert not miss.missing_keys
bb.eval().float(); bb.grad_checkpointing = False
bb.resolve_output_spatial_shape = lambda spatial, view_kind: tuple(int(d) for d in spatial)   # any patch-aligned crop, no halo
rng = np.random.default_rng(seed)
# a smooth random volume (sums of blurred noise) so the stats are scan-like, then uint8
v = rng.integers(0, 256, size=(S, S, S)).astype(np.float32)
v = (v + np.roll(v, 1, 0) + np.roll(v, 1, 1) + np.roll(v, 1, 2)) / 4
u8 = np.clip(v, 0, 255).astype(np.uint8)
x = normalize_robust(u8.astype(np.float32))
u8.tofile(f"{out}/ct.u8"); x.astype(np.float32).tofile(f"{out}/x.f32")
acts = {}
dp = bb.down_projection
def hook(name):
    def h(m, i, o): acts[name] = o.detach().float().numpy()
    return h
dp.stem.register_forward_hook(hook("stem"))
for i, st in enumerate(dp.stages): st.register_forward_hook(hook(f"stage{i}"))
if hasattr(dp, "final_proj"): dp.final_proj.register_forward_hook(hook("final_proj"))
bb.blocks[0].register_forward_hook(hook("block0"))
with torch.no_grad():
    o = bb.forward_features(torch.from_numpy(x)[None, None], view_kind="global")
for k, a in acts.items(): a.astype(np.float32).tofile(f"{out}/{k}.f32"); print(k, a.shape, float(np.abs(a).mean()))
for k in ("x_norm_clstoken", "x_norm_regtokens", "x_norm_patchtokens", "x_prenorm"):
    a = o[k].float().numpy(); a.astype(np.float32).tofile(f"{out}/{k}.f32"); print(k, a.shape, float(np.abs(a).mean()))
