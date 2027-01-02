# Vesuvius networks nwc must compile at near hardware-limit speed

Scope: the 27 net entries in the task list (about 33 distinct networks, counting gambiarra/dino3d and the four ink-ext nets separately). Training-patch sizes and precisions are as reported by each net's source notes. Inference-only nets are marked as such.

## Summary table

| # | Net | Source | Task | Arch | Training patch | Precision |
|---|-----|--------|------|------|----------------|-----------|
| 1 | wind96 (wind96-wk1-best) | src/unet.c, src/train.c (--task unwrap2) | 11-output winding/fit-field regression at 9.6um | 6-level 3D GN U-Net, ~11M params | P512 cube, B=1 per GPU, 2 GPUs | MX-fp4 convs, fp16 stem, fp32 master |
| 2 | ift3-24000 (ink, = ink96 fine-tuned) | src/unet.c, src/train.c (task ink / unwrap2 --ink-head 1) | 3D ink segmentation at 9.6um | 7-level GN U-Net, 16-wide top | v2 arm B: P576 | MX-fp4 3^3 convs, fp16 logits |
| 3 | papyrus / void (F-pool, F-full) | src/papyrus.h, src/unet.c | papyrus vs air, cutoff-conditioned | 4-level small GN U-Net | P256 B1 | MX-fp4 body, 16-bit or fp8 stem |
| 4 | restore (CT SR) | src/restore.[ch], nn_restore.cu | CT super-resolution / restoration | 6-level GN U-Net | P512 (P384 for A/B) | MX-fp4 acts, 16-bit input |
| 5 | dino-train | src/dino.c, src/nn_dino.cu | dense sheet-identity embeddings (16-d, recipe 32-d + 12 heads) | GN U-Net + optional bottleneck transformer | P512-768 | MX-fp4 convs, fp32 attention |
| 6 | vwt | src/vwt_net.c, nn_vwt*.cu | winding phase along rays | conv encoder + 6 axial attn pairs + pixel-shuffle head | slab 128x128x384, B2 | fp32 ref; bf16/MX fast path |
| 7 | villawind (inference) | src/villawind_net.c, nn_villawind.cu | published winding phase | vwt-family axial attention | slab 128x128x384 | fp16 GEMM, fp32 accum |
| 8 | dinovol (inference) | src/dinovol_net.c, nn_dinovol.cu | volume embeddings (64-d + 32-d ink) | CNN stem + 10-block ViT (480 wide) + FPN head | tile 192^3, 8^3 patches | fp16 storage, fp32 accum |
| 9 | hercuvit v0 (inference) | src/hercuvit_net.c, nn_hercuvit.cu | instance surface + 64 mask queries | dinovol encoder + decoupled pixel decoder + mask decoder | inference windows | fp16 convs, fp32 query decoder |
| 10 | surfrecto (inference) | src/surfrecto_net.c, nn_surfrecto.cu | recto surface probability | ResEnc-D U-Net with scSE, IN | 256^3 windows | fp16 NDHWC |
| 11a | gambiarra (inference) | src/ink3dext_net.c, nn_ink3dext.cu | 3D ink teacher at 4.8um | ResEnc-D, 5 stages, 24.5M | 128^3 crops (64^3 model input) | fp16 NDHWC |
| 11b | dino3d (inference) | src/ink3dext_net.c | 3D ink teacher at 2.4um | ResEnc-D, 7 stages | 256^3 crops | fp16 NDHWC |
| 12a | v8in (inference) | src/inkext_net.c, inkext.h | ink from rendered layer stacks | 3D ResNet-50 + 2D decoder | D24 T64 tiles | fp16, BN folded |
| 12b | Hecate24 / Hecate96 (inference) | src/inkext_net.c, nn_xnet.cu | ink, depth-attention collapse | ResNet-152 3D + 3D U-Net decoder (GN) | D64 T256 / D16 T64 | fp16 |
| 12c | Reader V3 (inference) | src/inkext_net.c | ink, hybrid depth stem | depth-fusion stem + 2D residual U-Net | D17 T384 | fp16 |
| 12d | ink9um (inference) | src/inkext_net.c | ink, hybrid depth stem | as Reader V3 | D17 T128 | fp16 |
| 13 | ultra U-Net | ~/trex-deps/ultra/NETSPEC.md, src/net.c, conv.cu, wgrad.cu | 3-class ink/papyrus/void + optional row groups | 6-level, 54.0M weights, 44 convs, WS convs, fold/unfold | 512^3 window, arenas | MX4 e2m1 + ue8m0 per 32 ch, SR grads, bf16 residual |
| 14 | ultra SSL heads (not backbone) | src/ssl_head*.c/.cu, docs/SSL.md | DINO/iBOT/KoLeo self-distillation heads | fp32 MLP heads 192/128 -> 2048 -> 2048 -> 256 + prototypes | same crops as backbone | fp32 masters, fp16 operands |
| 15 | Vesuvius NetworkFromConfig 3D UNet (surface/medial) | vesuvius/.../build_network_from_config.py, ps128_medial*.yaml | surface / medial surface | nnU-Net ResEnc-like, IN + LeakyReLU | 128^3 (ps128), 192^3 (ps192) | bf16 autocast |
| 16 | Fiber UNet (4-class) | scripts/fiber_5class/model.py, ps128_fibers.yaml | fiber / ink 4-class | same ResEnc UNet, 7 stages | 256^3 B2 (ps128 variant 128^3) | bf16 autocast |
| 17 | Ink UNet 3D (dino_guided v1/v2/v3, teacher) | vesuvius ink_detection model.py | ink, 1ch logit | default ResEnc UNet at 256^3 | 256^3 B2 | bf16 autocast |
| 18 | Ink Hybrid 3D-stem + 2D UNet (aligned21) | hybrid_3d2d.py | ink on 21-slice volumes | 3D stem (16 ch) + depth softmax fusion + 2D UNet | 17x128x128, B64 | fp16 autocast |
| 19 | Ink UNet 2.5D | model.py (unet_2p5d) | ink, Z as channels | 2D ResEnc UNet, in_ch = depth | config crop | fp16/bf16 |
| 20 | Guided ink UNet (DinoVol guide) | guidance.py, ps128_guided_*.yaml | ink with frozen DinoVol guide | light 3D UNet (5 stages) + frozen ViT guide | 128^3 B1 | bf16 autocast |
| 21 | MedNeXt v1/v2 (B, L) | vesuvius mednext/*.py | medial surface | ConvNeXt-style 3D blocks, depthwise large kernels | 128/192/256^3 B2 | bf16 autocast |
| 22 | Primus (EVA ViT 3D) | primus_wrapper.py, transformers/*.py | surface segmentation (MAE) | patch-16 ViT, EVA blocks, RoPE/PoPE, SwiGLU | 128^3 | bf16 autocast |
| 23 | DinoVol ViT-EVA (foundation model) | dinovol/dinovol_2/* | self-supervised volume embeddings | ViT-24, 864 wide, patch 16, 3D RoPE | global 96^3, local 48^3 | bf16 autocast |
| 24 | Kaggle surfaces (frozen DinoVol + UNet decoder) | dinovol/evals/kaggle_surfaces/* | surface segmentation eval | frozen ViT + trainable nnU-Net decoder | 192^3 B2 | bf16 (encoder frozen) |
| 25 | Lasagna 3D UNet (cos / grad_mag / direction) | lasagna/train_unet_3d.py | winding regression from CT, 8 ch | ResEnc UNet, regression head | 128^3 B2 | bf16/fp16 autocast |
| 26 | Ink ResNet3D + 2D decoder (inference) | ink-detection/optimized_inference/model_resnet3d*.py | ink tile logits | 3D ResNet encoder + 2D UNet decoder (BN) | 64x64 tiles, Z ~26-65 | fp16/fp32 |
| 27 | Ink TimeSformer (inference) | ink-detection/optimized_inference/model_timesformer.py | ink tile logits | dim 512, depth 8, heads 6, divided attn | 64x64 x 26 frames | fp16/fp32 |
| 28 | ss3d_painter (SS3D painter, test / benchmark net) | vincentl065/synthetic-scrolls-3d painter/common.py, inflate.py; examples/ss3d_paint.c | CT-like 96^3 blocks painted around a sheet geometry (EDM diffusion, 24 Heun steps) | 2D FiLM GN U-Net 64-256 with self-attention at the 2 coarsest levels + 27 Z couplings, 42.9M | 4 x 32 slices of 96^2 | bf16 autocast |
| 29 | scrollsr (2x CT super-resolution, inference) | JasonW25/Scroll-Super-Resolution (MIT) upscaler/model.py, upscale.py; examples/nets/scrollsr.c | 2x upscaling + sharpening of overview CT | 3-level GN U-Net (base 16/32/48) on [z, DoG(z)], trilinear 2x head | 96^3 tiles, overlap 24, Hann-blended | bf16 autocast (theirs) |
| 30 | inkpaint (2.4 um ink inpainting) | examples/inkpaint.h, examples/inkpaint.c | repaints a thin shell on the recto surface of real CT, conditioned on context, sheet geometry, a 3-state ink map and a scroll style (rectified flow) | 3D FiLM GN U-Net 32-256, convolutions only, 25.6M | 4 x 64^3 | f32 reference; 8 / 4-bit target |
| 31 | slicenet (whole-slice turns and sheet lines) | include/nt_slice.h, lib/slicenet.c, examples/slicenet.c | a scroll's whole cross-section, cut to the papyrus and never shrunk, one slice or a stack of 8, 16, 32 neighbours a step (`SLICE_ZW=32`: 3D convs over the stack first): sheet lines at full size, turn numbers at a quarter (a Poisson solve of predicted steps) | 2D GN U-Net 96-480 on 4 x 4 folded pixels, 4 attention blocks at 1/128 | up to 10240 x 10240, any shape | bf16 / fp8 |

## Layer lists

### 1. wind96 (production winding / fit-field net)
- Input 4 ch (CT z-score + 3 radial dir channels); output 11 ch (unwrap2: 0-1 phase, 2-7 nn^T, 8 density, 9-10 wind4). Task unwrap adds recto + ink (11 heads).
- Widths 32, 64, 96, 128, 160, 192; res at P512 = 512, 256, 128, 64, 32, 16.
- L0: conv 4->32 k3 s1 (enc0.c1, fp16); conv 32->32 k3 @512^3; down0 32->64 k3 s2.
- L1: 64->64 x2 @256^3; down1 64->96 s2.
- L2: 96->96 x2 @128^3; down2 96->128 s2.
- L3: 128->128 x2 @64^3; down3 128->160 s2.
- L4: 160->160 x2 @32^3; down4 160->192 s2.
- L5 (bottleneck): 192->192 x2 @16^3 (optional 2-block transformer, 4096 tokens at P512).
- Decoder L4..L0: trilinear 2x up fused into conv1 -> concat skip -> conv (dec_in->w) + conv (w->w) k3; widths 160, 128, 96, 32 (dec1, narrow via --dec-widths 0,32), 32.
- Head 1^3 32->11 @512^3.
- Options (default off): scale-cond (voxel-size code added to stem bias), GN variants (gn/none/ema/ws/slab for level-0 norm), wcrush experiments (+2 radial attn blocks, C192 heads of 48, PEG/RoPE, SwiGLU, QK-norm).

### 2. ift3-24000 (production ink net; v2 universal arm B shares shape)
- Widths 16, 16, 32, 64, 128, 192, 256 (7 levels); res at P512 = 512, 256, 128, 64, 32, 16, 8.
- L0: conv 4 (or 1+radial) -> 16, 16 -> 16 k3 @512^3; down0 16->16 s2.
- L1: 16 x2 @256^3; down1 16->32. L2: 32 x2 @128^3; down2 32->64. L3: 64 x2 @64^3; down3 64->128.
- L4: 128 x2 @32^3; down4 128->192. L5: 192 x2 @16^3; down5 192->256. L6: 256 x2 @8^3.
- Decoder mirrors with up + concat + 2 convs k3. Head 1^3 16->1 (ink); v2 head 12 outputs (ink logit as channel 11).
- Run via `predict` x3 with frozen GN; window 1024 halo 0 (or 1088/32). Train v2 arm B at P576, B1/GPU, 150k steps.

### 3. papyrus / void net (F-pool, F-full)
- F-full: widths 16, 32, 64, 96 (1.3M params) at P256: L0 2x conv3^3 (1/4 -> 16); down s2 -> 32 -> 64 -> 96; decoder up + concat + 2 convs; head 1^3 -> 1.
- F-pool: widths 32, 64, 96, 128 (3.1M) on the 2x2x2 block-mean grid (128^3 for P256), trilinear upsampled logits.
- Train P256 B1, 7048 steps, Muon 0.01 WSD, soft targets tau 2-8, sigma 1, dice 0. Predict window 544, halo 16.

### 4. restore (CT super-resolution)
- Widths 16, 32, 64, 96, 128, 192; res 512..16 at P512. Same conv3^3 x2 per level + stride-2 down + trilinear up + 1^3 head.
- Output 1 ch (2 with uncertainty log-scale).

### 5. dino-train (own dense embedding net)
- Same GN U-Net, ~up to 192 wide at bottleneck (6 levels, C192 at 16^3 at P512); optional hybrid bottleneck transformer (width 192, 4 heads of 48, PEG/RoPE, SwiGLU, QK-norm; --attn-blocks).
- Head 1^3 -> D=16 (recipe 32-d embedding + 12 dense heads = 48 out); optional registers.
- Student + EMA teacher forward; bottleneck tokens 4096 at P512, 13824 at P768.

### 6. vwt (trainable ray-attention winding model)
- Input slab 128 x 128 x 384 (2 ch: CT, valid; optional frozen wind96 trunk features).
- Encoder stages s=0..2: conv3^3 stride (2,2,1) Cin -> 32/64/96 + LN + GELU, conv3^3 + LN + GELU (res 64^2x384, 32^2x384, 16^2x384).
- trunk_in 1x1 96 -> 192 + LN + GELU; stem 2 x [conv3 192 + LN + GELU, conv3 + LN, residual].
- 6 x [ray attention over L=384 per column (RoPE, 192 ch) + transverse attention over 16^2 plane per ray pos (RoPE on i,j)], each pre-LN + MLP.
- Decoder: up2 + skip1 (192+64 -> 96) conv3 LN GELU x2 @32^2; up2 + skip0 1x1 -> 32 LN GELU; 1x1 -> 4; pixel shuffle 2; softplus increments; cumsum along ray.
- Default cfg: ch 32,64,96; trunk 192; stem 2; blocks 6; heads 4; mlp 256; dec 96. Train AdamW 5e-4, batch 2, 50k steps.

### 7. villawind (inference)
- Slab 128 x 128 x 384. 3 stages conv3 s(2,2,1) + LN + GELU x2; 1x1 -> 192; 2 res conv3 blocks; 6 x (ray attn + transverse attn over 16^2, 6 heads of 32, MLP 768, relative bias, distance clamp 128); decoder 2x conv3 96; head 1x1 32 -> 1x1 4 -> pixel shuffle -> softplus -> cumsum.

### 8. dinovol (inference)
- CNN stem (1 -> 32 conv + ch-LN + ReLU); BasicBlockD stages 32/64/128/256 at strides 1,2,2,2, depths 1,2,2,1; 1x1 to 480.
- Tokens: 8^3 patches (192^3 tile -> 24^3 tokens), cls + 4 registers.
- 10 EVA blocks (480 wide, 10 heads of 48, per-block mixed 3D RoPE, layer scale, SwiGLU 6912 -> 3456), final LN.
- PointDenseHead FPN: 1x1 -> 64, up x2, grouped 3^3 + GELU + 1x1; MLP 768 -> 384 -> 384 + shortcut; LN; unit-norm readouts (64-d dense + 32-d ink). Variant dinovol_ps8_9.6um: width 288.

### 9. hercuvit v0 (inference)
- Encoder = dinovol_ps8_9.6um (CNN stem 16/48/128/192 at strides 1,2,2,2 + 288-wide ViT, 10 blocks x 6 heads of 48, 4 regs).
- DecoupledPixelEncoder: per stage ConvTranspose3d k2 s2 -> ch-LN -> concat skip -> 2 BasicBlockD (conv3 + IN + LReLU 0.01); widths 128 @1/4, 48 @1/2, 32 @1.
- 1x1 surface head (2 classes, margin).
- DecoupledMaskDecoder: 64 queries width 32, 6 layers of 4 heads of 8 with QK-LN; masked cross-attn over trilinear U1 pools at 1/32, 1/16, 1/8 (+3D sine PE, level emb); self-attn; MLP 128; mask logits = embedding . U1.

### 10. surfrecto (inference)
- Stem conv3 1 -> 32 + IN + LReLU. 7 encoder stages of BasicBlockD (conv3 + IN + LReLU, conv3 + IN, scSE gate, residual; skip = AvgPool3d(2) + 1x1 + IN on strided first block).
- Widths 32, 64, 128, 256, 320, 320, 320; blocks 1, 3, 4, 6, 6, 6, 6; scSE reduction 8, 8, 8, 16, 24, 24, 24.
- 6 decoder stages: ConvTranspose3d k2 s2 -> concat skip -> conv3 + IN + LReLU; 1x1 head 32 -> 2.
- P256 res 256, 128, 64, 32, 16, 8, 4.

### 11a. gambiarra (inference, 4.8um teacher)
- No stem; 5 stages, widths 32, 64, 128, 256, 320; blocks 1, 2, 2, 2, 2; strided first block of stages 1-4; 24.5M params.
- Input 64^3 (128^3 crop avg-pooled 2); res 64, 32, 16, 8, 4. 1x1 ink head; no deep supervision.
- With its published checkpoint (scrollprize/ink_paris4_3d_4.8um_gambiarra): lib/ink_gambiarra.c, the inksdk profile
  `gambiarra@paris4-4.8um` (not an SDK profile). It runs on a surface volume rendered at 4.8 um a pixel and a layer
  (`surfrender render --res`): central 64 layers, 64^2 tiles at stride 32, p1 / p99 of a 128^2 x 64 parent, the mean of the 9
  central layers' voxel probabilities, gaussian blend (sigma 8). The net matches PyTorch to 2e-7 on the checkpoint; the test
  ink_gambiarra (scripts/gambiarra_fixture.py) runs a shrunk net with synthetic weights.

### 11b. dino3d (inference, 2.4um teacher)
- Stem conv3 1 -> 32 + IN + LReLU; 7 stages widths 32, 64, 128, 256, 320, 320, 320; blocks 1, 3, 4, 6, 6, 6, 6; 6 decoder stages.
- Input 256^3 crop; logits pooled 2 to 128^3. Gaussian blend sigma 16.

### 12a. v8in (inference)
- 3D ResNet-50 (bottleneck 3, 4, 6, 3; planes 64..512 x4; BN folded). Stem conv k7 stride (1,2,2) + maxpool 2D k3 s2; depth-max per level.
- 2D decoder (3 convs ReLU + concat bilinear up); 1x1 logit. Input D24 T64 upsampled to 96 x 256 x 256.

### 12b. Hecate24 / Hecate96 (inference)
- ResNet-152 3D encoder + 3D U-Net decoder with ResConvBlock3D (GroupNorm 32 + ReLU); 'zscale' masked-softmax depth-attention collapse (nn_xnet.cu xhecate_collapse).
- Hecate24: D64 T256. Hecate96: D16 T64.

### 12c / 12d. Reader V3 and ink9um (inference)
- Koine hybrid 3D depth-fusion stem (depth softmax attention + max, 2c channels) + 2D residual U-Net (BasicBlockD, IN). Reader V3: D17 T384 stride 192. ink9um: D17 T128.
- The LimeGS/ink-sdk "ink9um" lane in nwc's own graph API: lib/ink_ink9um.c (include/nt_ink.h), all 11 SDK profiles (scrollprize
  seed42 / seed43, reader v2 / v3 / v4, argus v2 / v3, rectina m4, trace v3b, dense-native, jeff 0846a sub8). One architecture:
  villa `vesuvius_unet_3d_stem_2d` (stem 16; 6 stages 32 64 128 256 320 320 of 1 3 4 6 6 6 BasicBlockD; ConvBlock decoder; 34.5M
  parameters), built from the checkpoint's own config (read with `nt_pt_json`); tile 128 (seed42 / 43, reader-v2, trace,
  dense-native) or 384 (the rest; argus's SDK profiles say 256 but upstream runs its crop_size 384). The pipeline is villa
  infer.py's as the SDK runs it: central 17 layers (reversed for the reverse map), overlap 0.5, per-patch vesuvius
  normalize_robust (1st / 99th percentile clip, median, 1.4826 MAD), all-zero patches skipped, Hann blend, uint8 maps.
  Training: `inksdk train` runs the config's train.py recipe (label-smoothed BCE + 0.25 dice, grad clip, SGD nesterov 0.99 or
  AdamW, warmup cosine); reader-v4 (BrierNNPU term) and jeff (neg_weight BCE) use loss terms not ported. Tests: ink_ink9um,
  ink_ink9um_train (scripts/inksdk_fixture.py ink9um: villa's own code on a shrunk net); `build/examples/inksdk run` matches
  scripts/inksdk_ref.py (infer.py in-process).

### 13. ultra U-Net (54.0M weights, 44 convs; NETSPEC normative)
- Window 512^3 training (multiples of 32 for smaller). Input expand u8 -> 32 ch (fixed).
- No stride-2 conv or pooling; downsample = space-to-depth fold (2x2x2 -> channels, x8); upsample = conv expanding to 8*w_l then unfold (depth-to-space).
- All convs 3^3 stride 1 with bias, scaled weight standardisation, no normalization layers; ReLU applied on read.
- Encoder (grid per level): e0a 32->32, e0b 32->32 @512^3; fold -> 256ch; e1a 256->64, e1b 64->64 @256^3; fold -> 512ch; e2a 512->96, e2b 96->96 @128^3; fold -> 768ch; e3a 768->128, e3b 128->128 @64^3; fold -> 1024ch; e4a 1024->160, e4b 160->160 @32^3; fold -> 1280ch; e5a 1280->192, e5b 192->192 @16^3.
- Bottleneck: 8 residual blocks R1..R8 at 192 ch @16^3, each x + s_k*(conv(conv(x))), bf16 residual stream (16 convs).
- Decoder l=4..0: u_l conv w_{l+1} -> 8*w_l on grid l+1 (then unfold), concat with e_l, d_la (2w_l -> w_l), d_lb (w_l -> w_l).
  - u4 192->1280, d4a 320->160, d4b 160->160 @32^3.
  - u3 160->1024, d3a 256->128, d3b 128->128 @64^3.
  - u2 128->768, d2a 192->96, d2b 96->96 @128^3.
  - u1 96->512, d1a 128->64, d1b 64->64 @256^3.
  - u0 64->256, d0a 64->32, d0b 32->32 @512^3.
- Head conv3 32->32 (rows >= K zero), fp32 logits, 512^3.
- Row groups (optional): grey MGM rows 3-18, surface 19-20, fibre 21-23, geometry 24-31.
- Inference 288^3 windows (264 zero-padded), stride 230, separable ramp blend. Z-slab mode for >512^3.

### 14. ultra SSL heads (not backbone; not in checkpoint)
- Global head: Linear 192 -> 2048, GELU, 2048 -> 2048, GELU, 2048 -> 256, L2 norm, weight-normed prototypes 256 -> 4096 (on bottleneck m, mean-pooled).
- Dense head: Linear 128 -> 2048, GELU, 2048 -> 2048, GELU, 2048 -> 256, L2 norm, prototypes 256 -> 8192 (per cell at level 3, 64^3 at 512^3).
- MGM reuses head rows 3-18. EMA teacher 0.994. 13.25M params total. Dense queue 16384, KoLeo queue 256.

### 15. Vesuvius NetworkFromConfig 3D UNet (surface / medial, ps128 and ps192)
- ps128: S0 res128 conv3 1 -> 32 + block 32 -> 32; S1 res64 3 blocks 32 -> 64; S2 res32 4 blocks 64 -> 128; S3 res16 6 blocks 128 -> 256; S4 res8 6 blocks 256 -> 320; S5 res4 6 blocks 320 -> 320.
- Decoder: 5 x (convT k2 s2 Cin -> Cskip, concat, 3^3 ConvBlock 2*Cskip -> Cskip, IN, LeakyReLU) at res 8..128, widths 320, 256, 128, 64, 32.
- Head 1x1x1 32 -> 2 (CE) or 1 (medial). Optional SE per stage (ps128_medial_se), stochastic depth.
- ps192: 6 stages, same widths and blocks, explicit config.

### 16. Fiber UNet (4-class)
- 256^3 patch, 7 stages, widths 32, 64, 128, 256, 320, 320, 320; enc blocks 1, 3, 4, 6, 6, 6, 6; res 256 .. 4.
- Decoder convT + concat + 1 conv per stage; head 1x1x1 32 -> 4 (2 for ps128_fibers).

### 17. Ink UNet 3D (dino_guided v1/v2/v3, teacher, fullsup)
- Default ResEnc UNet at 256^3: 7 stages, widths 32..320, blocks 1, 3, 4, 6, 6, 6, 6; IN + LeakyReLU; convT upsampling; head 32 -> 1.

### 18. Ink Hybrid 3D-stem + 2D UNet (aligned21)
- Stem on 17 x 128 x 128: Conv3d 1 -> 16 (k3) + IN + LReLU; Conv3d 16 -> 16 + IN + LReLU; 1x1x1 attention logits 16 -> 1 (zero-init); softmax over Z (fp32); sum_z + max_z -> 32 ch 2D map.
- 2D UNet at 128^2: widths 32, 64, 128, 256, 320, 320 (res 128..4), blocks 1, 3, 4, 6, 6, 6; convT2d + ConvBlock decoder; head 1x1 32 -> 1.

### 19. Ink UNet 2.5D
- 2D ResEnc UNet widths 32, 64, 128, 256, 320, 320; first conv Cin = Z -> 32.

### 20. Guided ink UNet (DinoVol guide variants)
- Light 3D UNet: 5 stages, widths 32, 64, 128, 256, 320, 1 block per stage, res 128, 64, 32, 16, 8; head 32 -> 2.
- Frozen DinoVol ViT guide (patch 16, 8^3 tokens at 128^3), tokenbook 256; guide loss weight 0.25.

### 21. MedNeXt v1 / v2 (B, L)
- Stem 1x1x1 1 -> C; 4 encoder levels + bottleneck; ConvNeXt blocks (depthwise 3^3 or 5^3, GN/LN, 1x1x1 expand then GELU, 1x1x1 project); strided down blocks; transposed-conv up blocks; additive skips; head 1x1x1 -> 2. Block counts per model id (B or L).

### 22. Primus (EVA ViT 3D)
- Patch embed conv k=s=16 1 -> embed_dim; N EVA blocks (LN, MHA with RoPE or PoPE, SwiGLU); token grid 8^3 for 128^3; patch decode back to full res; head 1x1x1.

### 23. DinoVol ViT-EVA (self-supervised foundation model)
- Patch 16^3, embed 864, depth 24, 16 heads x 54, SwiGLU ratio 8/3 (864 -> 2304 -> 864), axial 3D RoPE, 4 registers + CLS, pre-LN, qkv bias.
- Patch embed Conv3d(1 -> 864, k16, s16) (or 'deeper' CNN stem). Global crops 96^3 (6^3 = 216 tokens), local 48^3 (27 tokens).
- DINO + iBOT heads, EMA teacher, KoLeo.

### 24. Kaggle surfaces (frozen DinoVol encoder + UNet decoder)
- Frozen DinoVol (deeper embedding: CNN skips at full-res, ViT bottleneck 864 x 12^3 at 192^3).
- Trainable nnU-Net decoder (BasicBlockD, 2 convs per stage, IN3d, LeakyReLU, convT, 3^3) back to 192^3; 2 classes. AdamW lr 1e-4, 50k steps.

### 25. Lasagna 3D UNet (cos / grad_mag / direction)
- ResEnc UNet at 128^3: widths 32, 64, 128, 256, 320, 320 (res 128..4); head 32 -> 8 (cos, grad_mag, 3x2 double-angle). Output sigmoid or clamp; masked multi-scale MSE.

### 26. Ink ResNet3D + 2D decoder (inference)
- 3D ResNet-18/34/50 encoder on 1 ch (stem conv7 s2 + maxpool, 4 residual stages C 64..512 with stride 2); max over Z per level; Conv2d 3x3 + BN + ReLU decoder with bilinear up; 1x1 logit. Tile 64 x 64, Z ~26-65.

### 27. Ink TimeSformer (inference)
- dim 512, depth 8, heads 6 x 64, patch 16 on 64 x 64 frames (26 frames): 16 patch tokens per frame; 8 blocks of divided temporal + spatial attention + MLP; head -> 16 logits -> 4 x 4 -> 16x upsample to 64 x 64.


## The LimeGS/ink-sdk models (lib/ink*.c, include/nt_ink.h)

Every model of [LimeGS/ink-sdk](https://github.com/LimeGS/ink-sdk) (7a8c6c8) runs in nwc's own graph API, from the SDK's exact
checkpoints (safetensors f32 / f16 / bf16 / f64, or torch .pth / .ckpt), together with the SDK's pipeline: normalisation, depth
choice and order, tiling, stride, blend, and the forward / reverse maps. `inksdk list` shows the profiles.
`build/examples/inksdk run PROFILE --models DIR --vol F D H W` (or `--zarr P --box z y x d h w`) writes the maps.
`--ref DIR` compares them with `scripts/inksdk_ref.py` (the SDK's adapters in PyTorch). `--tiles DIR` compares the net alone on
the reference's tiles. `--bench N` times the pipeline. `inksdk train PROFILE --labels L.u8` runs the family's training recipe
where the original code exists. Run on the GPU with `NWC_BACKEND=gpu`; the default backend is the CPU.

| family | profiles | net | pipeline | training |
|---|---|---|---|---|
| timesformer | gp-scroll1, large-scroll1, scroll5 | lucidrains TimeSformer 0.4.1: dim 512, depth 8 (large 16), heads 6 (large 8), head 64; divided time / space attention with a cls token, rotary (rotate_every_two), GEGLU; 16 logits per 64x64 tile, sigmoid, bilinear to 64 | central 26 planes, clip 200 / 200, reverse depth order; tile 64 stride 16 over tiles with any CT; np.hanning blend | train_timesformer_og.py (VILLA archived): 0.5 Dice + 0.5 soft BCE (0.25), clip 1, AdamW 3e-5 |
| v8in | ink-8um-v8in, jeff-0846a-sub8, pherc0306b-ahn-s0/s1/s2 | InstanceNorm3d(1), trilinear to 96x256x256, ResNet3D-50 (Bottleneck 3 4 6 3), depth max per level, 2D decoder, 1x1 logit, bilinear to the tile | central 24 planes, clip 200 / 255; coverage closed by a 7x7 ellipse; tile 64 stride 21 fully inside it; gaussian-kernel blend | the v8-in trainer (training/configs/v8in.json): 0.5 Dice + 0.5 soft BCE, clip 1, AdamW 2e-5 wd 1e-6, BN on batch statistics |
| ink9um | 11 (seed42/43, reader v2/v3/v4, argus v2/v3, rectina m4, trace v3b, dense-native, jeff) | villa vesuvius_unet_3d_stem_2d from each checkpoint's config (section 12c / 12d) | villa infer.py: central 17, robust MAD, overlap 0.5, Hann, all-zero patches skipped | the config's train.py (not reader-v4, jeff) |
| studio | softloss-20261023, jeff-0846a-sub8 | DeepResidualUNet (3D residual encoder, depth collapse, 2D decoder) | central 16 planes, 128 windows reflect-padded, clip 200 / 255, central 96 Hann-blended at stride 64 | train_softloss.py: soft loss (BCE 0.25 smoothing + Dice, central 96, Dropout3d), AdamW 6e-5 wd .01, clip 1 |
| canonical2um | r152-3ddec-v2-l5-epoch13 | ResNet3D-152 encoder + Decoder3DUNet (lib/ink_r152.c) | 62 planes at 2.4 um, tile 256 stride 128, forward | none: the Lightning training code is not public |
| hecate | 2.4um, 9.6um | ResNet3D-152 + 3D U-Net with ResConvBlock3D (GN 32), per-depth logits, depth-coordinate attention collapse (9.6: a 3^3 stem, no max-pool) | 64 / 16 planes, margin, CT-support mask, uint8 maps | none: no Hecate trainer upstream |

`build/examples/inksurf URL|DIR OUT PROFILE.. ` runs them on a published surface volume of any size (one level of a raw zarr v2),
fetching the chunks' middle layers by range while the nets run; the map is `inksdk run`'s on the whole volume, several nets run side
by side on the same rows, and a stopped run goes on where its files end (examples/inksurf.c's head has the options).

canonical_2um and hecate@2.4um spend 4 windows on each pixel at the profile's tile 256, stride 128. With `--tile 512 --stride 384
--batch 1` (inksurf: `PROFILE,tile=512,stride=384,batch=1`) they spend 1.8, and take 7.7 s instead of 16.2 to 17.0 for 2048 x 2048 px on an RTX 5060 Ti
(2026-12-23, mcc 6e8ffa9). Subsampling before the strided 1x1x1 convs took another 3.5 %. Measured on 2048
rows across Paris 4 20231210121321 (39980 px, 4.3 cm^2 of papyrus, both nets in one inksurf run from the public bucket), AUC on the team's
labels; the errors are over the 6 blocks of 2048 columns with enough labels:

| | hecate | canonical | hecate AUC | canonical AUC |
|---|---|---|---|---|
| the profile's windows, 16-bit | 361 s | 355 s | .9415 | .9219 |
| 512 / 384, 16-bit | 176 s | 167 s | .9399 | .9272 |
| 512 / 384, 8-bit activations (`prec=` a file holding `* 8....`) | 141 s | 134 s | .9405 | .9267 |

8-bit against 16-bit, a block: hecate +.0008 +- .0011, canonical +.0018 +- .0012; correlation .9987 and .9907. Large windows against the
profile's, a block: hecate -.0066 +- .0035 (a small loss is likely on this scroll; on a PHerc0139 w040 square +.0011), canonical -.0011 +- .0188.

dino3d@guided-78k (scrollprize/ink_3d_dino_guided, lib/ink_dino3d.c; tested in lib/ink_dino3d_test.c) needs 128 layers at 2.4 um, more than the 109 published.

### reader-v5

`inksdk run reader5@v5 --ckpt reader-v5.pt --vol F D H W` runs Reader V5 by Domenico Russo (https://github.com/DomRusso2/reader-v5, code MIT,
weights CC BY-NC 4.0: fetched from there, not in this repository) on a surface volume at 8 to 9.6 um: 21 layers, tiles of 384 px at
stride 192, both layer orders (`--dir auto`: the order its autofocus nets prefer; `--offsets`: their focus offsets). 64.4 M
parameters, 680 GMAC a tile: a volumetric reader on the plain and the focused layers (one batch of 2, 571 GMAC), a planar one (77)
and two autofocus nets (29 together). lib/ink_reader5.c; `nwc test ink_reader5` checks a shrunk net against the author's code.
Not ported: his repeated passes and tilted views (`--passes`, `--view`).

Its number formats, `--prec` (`ink_formats`). All three keep large buffers in bf16 and run Winograd's products in f16; weights are
e4m3 under fp8 layers and where the rules put them:

- `mixed`, the default: fp8 in the planar encoder's stages 2, 4 and 5 and the volumetric encoder's last stage.
- `16bit`: no fp8 activations.
- `fast`: fp8 also in the volumetric encoder's stages 2 and 3, its down-sampling convs and decoder, and the rest of the planar encoder
  and decoder. Never the autofocus nets: in fp8 their offset moved and one pixel changed by .052.

On one RTX 5060 Ti at 2355 MHz (2026-12-24, mcc 94659a5), a 21 x 1300 x 1700 stack, 48 tiles an order, both orders, batch 1, the
fastest of 5 runs. Differences are from PyTorch's f32 maps, over the whole map, the worse order:

| | ms a tile, untuned | tuned | correlation | mean difference | largest | IoU of ink > .5 |
|---|---|---|---|---|---|---|
| PyTorch, bf16 autocast (batch 6) | 151.6 | | .999970 | 5.4e-4 | .0046 | .9919 |
| `16bit` | 63.4 | 62.7 | .999990 | 3.3e-4 | .0043 | .9932 |
| `mixed` | 61.0 | 60.3 | .999988 | 3.9e-4 | .0049 | .9925 |
| `fast` | 55.6 | 53.6 | .99970 | 1.8e-3 | .0248 | .9645 |
| fp8 everywhere (rejected; the worse of the map's two ends) | 61.8 | | .9969 | 6.0e-3 | .048 | .850 |

The layers were chosen on the tiles left of column 700; right of column 960, no tile in common, the differences are the same size.
What a difference of that size does to reading a text was not measured. The floor of the kernels (arithmetic at the measured rates,
or memory at 448 GB/s, the larger of the two for each) sums to 28.7 ms in `mixed` and 26.1 in `fast`.

### ink2d

A small 2D ink net of our own (lib/ink_ink2d.c) for a first look at a strip: 2.81 million parameters, Reader V3's shape with narrower layers, random weights
at the start, taught by the mean of the maps of Reader V3, Reader V4 (Domenico Russo) and Studio (Priyank Aranke). It does not take their place: it
loses fine detail in letters, and it marks some 3 % of papyrus that is most likely blank. Weights, scores and the scrolls it was taught on:
https://dl.ash2txt.org/community-uploads/forrest/models/ink2d-small-2.8m/ (CC BY-NC 4.0, because of Studio's maps). Only the reading is here, not the training.

One command from a published strip to its map, on a machine with an NVIDIA card (`make examples` first):

    U=https://dl.ash2txt.org/community-uploads/forrest/models/ink2d-small-2.8m W=ink2d-small-2.8m
    V=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/segments/20250108000000-w025_2025010863/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr/0
    curl -f --create-dirs -o models/$W/$W.safetensors $U/$W.safetensors &&
    NWC_BACKEND=gpu build/examples/inksurf $V out ink2d@small-2.8m,views=4

- **In:** the 17 middle layers of a strip, 8 to 9.6 um apart and as fine in the plane, u8. The papyrus' inside comes first, the written face is the middle
  layer, and what lies in front of it comes last; most published strips are stored so. `--order r` reads the layers the other way round. A strip rendered
  at 2.4 um: its level 2 with `--bin 4`.
- **Out:** `out/ink2d@small-2.8m.u8`, [rows][columns]: 0 where there is no papyrus, else 1 + 254 p.
- **No seams:** windows of 256 every 128 px run through the whole strip, their logits are averaged under a Hann window, and the sigmoid comes last.
  `views=4` reads each window also mirrored, upside down and both.
- `inksdk run ink2d@small-2.8m --ckpt FILE --vol F D H W` (or `--zarr P --box z y x d h w`) reads a volume of layers or a box of a zarr, both orders, with `--tta 4` for
  the four views.

The maps against those of the program it was trained in, on a piece of 640 x 640 px with writing (PHerc0139, RTX 5080), with `--prec 32bit`: no pixel further apart than .002 with one view and .0035 with
four, .001 on the mean, which is the rounding of the 8-bit map they were compared with. The default keeps the maps between the layers in bf16: at most
.011 from `32bit` on 11.5 cm2, .0003 on the mean, r 1.00000, a sixth less time.

The nets alone on one RTX 5080 (inksdk, 17 x 2560 x 5120 px = 11.5 cm2, one layer order, untuned, the fastest of 3 to 5 runs, 2026-12-29):

| | windows | s | cm2 a second |
|---|---|---|---|
| ink2d, one view | 256 every 128 | .92 | 12.5 |
| ink2d, `views=4` | the same, 4 times | 2.81 | 4.1 |
| Reader V3 | 384 every 192 | 1.64 | 7.0 |
| Reader V4, `--prec 16bit` | the same | 1.65 | 7.0 |
| Studio, `--prec mixed` | 128 every 64 | 21.1 | .55 |

`nwc test ink_ink2d` checks the net against Reader V3's (the same weights, the biases 0), the pipeline against its rule written down once more, the views,
strips one window high, and the shape read from the file's metadata.

### ink_9um: maps in 16 bits

Reader V3, V4 and the other `ink_9um` profiles multiply in bf16, as their authors' own runs do, and kept the maps between the layers in f32.
`--prec 16bit` keeps those in bf16 too (`nt_store16`): 3.2 instead of 6.0 GB read and written a step of two windows, half the arena.
It is the default of `ink_9um@reader-v3`; the others keep `--prec 32bit` unless asked.

| 64 windows of 384, both orders, batch 2 | before | `16bit`, and the 12 x 12 level as direct convs |
|---|---|---|
| Reader V3, RTX 4070 Ti Super | .587 s | .476 s |
| Reader V4, the same | .586 s | .476 s |
| Reader V3, RTX 3090 | .760 s | .640 s |
| Reader V4, the same | .755 s | .626 s |
| Reader V3, RTX 5080 Laptop | .69 s | .55 s |
| Reader V4, the same | .74 s | .55 s |

Medians of four rounds, in turns; V4's two on the 4070 Ti Super come from two sessions half an hour apart, V3 beside them at .585 in both. At batch 1,
the better one before, both nets took .573 s there. V4 with its f32 maps gains 3 % (RTX 3090: .752 -> .728 s).

Maps of five real strips (PHerc0139 w034 and w047, PHerc0009B, PHerc0343P, one more), both orders, by the rule for Studio and V5 (correlation
.999, no pixel over .05 apart):

| | against f32 throughout: lowest r, largest, largest mean | against the maps before: largest | |
|---|---|---|---|
| V3 before | .99996, .0087, .0004 | | |
| V3 `16bit` | .99992, .0107, .0005 | .0089 | passes |
| V4 before | .99989, .0489, .0005 | | |
| V4 `16bit` | .99984, .0439, .0005 | .0549 | passes against f32; against the maps before 3 of 10 maps have a pixel over .05 (one in 2.2 million in the two counted) |
| KALAMOS S, its two nets, f32 maps | .99992, .0132, .0009 | | |
| the same, `16bit` | .99992, .0216, .0010 | .0138 | passes |
| the mean of the two nets, `16bit` | .99995, .0128, .0006 | .0140 | passes |

V4 is the more restless of the two: its maps before were as far from f32 as the new ones are. KALAMOS S (V3's net with other weights, twice) runs
through V3's profile; its rows are from four other strips of 1536 x 1536, an RTX 3090.

### Studio: mixed or 16-bit

`inksdk run studio@softloss-20261023` runs in a mix of formats on the GPU: the activations are 8-bit (fp8) everywhere but in the
stem, the first residual block and the head, which stay 16-bit. `--prec 16bit` computes on 16-bit activations throughout
(`NWC_PREC=auto`'s rules: their weights are 8-bit in both settings): use it for faint marks and for the final pages papyrologists
read, where a small local difference may matter. Other checkpoints (`--ckpt`,
jeff-0846a-sub8) run in 16 bits unless `--prec mixed` asks: the mix was judged on this one. So does this one on an RTX 30 or 40: only
the 50 series multiplies 8-bit blocks with their scales in hardware, and on the others the 16-bit convs, most of them Winograd's, are the
faster (RTX 4070 Ti Super, 17 x 1280 x 1280 px, untuned: windows of 256 6.45 s in `mixed`, 5.26 in `16bit`; of 128 14.0 and 11.4 s; the
maps .019 apart at most, .001 on the mean). Windows whose central 96 px hold no
papyrus are skipped, and `run` takes 16 windows a step.

Whole sheets on one RTX 5060 Ti (2026-12-21, mcc 4046d51, both layer orders):

| | PHerc1756p 000022 | PHerc0139 w047 | w047 text AUC, right / wrong order | map correlation with 16-bit | largest pixel difference |
|---|---|---|---|---|---|
| before (16-bit, 8 windows, none skipped) | 370 s | 917 s | .9390 / .5352 | | |
| `--prec 16bit` | 205 s | 693 s | .9390 / .5352 | > .99999 | .004 |
| `--prec mixed` | 159 s | 541 s | .9389 / .5352 | .9997 to .9999 | .041 |
| all layers 8-bit (rejected) | 156 s | 523 s | .9354 / .5331 | .911 to .978 | .58 |

The limits, set before any map was made: text AUC within .002 in each order, correlation .999 or more in each order on both sheets,
the same preferred order. Read again on mcc 6e8ffa9 through this program (w047, a cold kernel cache in both): 558 against 711 s,
AUC .9389 / .5352 against .9390 / .5352, correlation .99988 / .99976.

Since December 26 both settings are faster at the same maps: large maps are kept in bf16 and each 8-bit map is stored once, a
conv writes the map after it and adds up its group norm's statistics, and the weights are packed once (`nt_store16(NT_S16_MX)`,
[internals.md](internals.md)). In `--prec mixed` the convs' own outputs, read by a group norm and the residual sum alone, are not
rounded to 8 bits any more. One layer order of 17 x 1024 x 2048 px, 561 windows, seconds for the second of two runs, untuned
(mcc 6290473; differences are from the maps of the old `16bit`):

| | RTX 5060 Ti | RTX 5080 Laptop | correlation | mean difference | largest | other side of .5 |
|---|---|---|---|---|---|---|
| before, `16bit` | 19.0 s | 17.5 s | | | | |
| before, `mixed` | 15.0 s | 13.3 s | .99962 | .0023 | .029 | .19 % |
| `16bit` | 13.5 s | | > .99999 | .0002 | .005 | .02 % |
| `mixed` | 10.1 s | 9.2 s | .99980 | .0017 | .024 | .16 % |

The group norms in one pass (6dd060a, 1 January 2027) took the places away that one line of the `mixed` list names, and `mixed` stopped at its start until the line
was made optional; `nwc test ink_formats_studio` and its four fellows now hold every ink net's default list against its graph. The maps of `mixed` are as before:
230 pieces of 256 x 256 px of two scrolls, correlation with the older program's `mixed` .999998, mean difference .0003, largest .0064.

Tuned (`NWC_TUNE` not set) `mixed` takes 9.2 instead of 10.1 s on the RTX 5060 Ti; the first run on a card takes some 15 s longer
for it there, some 40 s on the laptop.

`--tile 256` and `--tile 384` run larger windows with the same 32 px of overlap, so each pixel is computed 1.8 and 1.4 times
instead of 4: 7.0 and 5.1 s for the crop above on the RTX 5060 Ti. The net's group norms then take their mean over a larger
window, so the maps differ, and the default stays 128: they did not pass the second half of the rule set beforehand.

| against 128 / 64, reading order | 128 / 96 | 256 / 192 | 384 / 320 |
|---|---|---|---|
| AUC, fragment 5 (.784) | -.007 +- .013 | -.014 +- .015 | -.012 +- .018 |
| AUC, fragment 6 (.885) | -.005 +- .004 | -.001 +- .004 | -.001 +- .005 |
| AUC, four Paris 4 boxes (.816) | -.032 +- .011 | +.003 +- .012 | -.004 +- .010 |
| 10 cm2 of PHerc1585p: areas over .5 of 50 px or more held, both ways (95 % asked) | | 74, 93 % | 69, 89 % |
| the same, 2000 px or more | | 92, 98 % | 89, 97 % |

128 / 64 against itself on a grid shifted by 32 px holds 82 % of all such areas and 98 and 97 % of the large ones (measured
afterwards), so 95 % of all was more than any grid gives, but the large windows also lose more of the large areas than a shift
does. With 256 all letters of the sheet are there and what is missing are weak spots between them, one of them long enough for a
stroke; with 384 the windows' borders cut strokes. 256 will do to find where writing is, not for a page to be read.

For training labels, where much matters more than every weak stroke, 256 is a fair choice. Many pieces of papyrus in one volume,
each a rectangle with a row or column of 0 around it, are read with `--ask FILE` (u8 [H][W]: 0 between pieces, 1 a piece's pixel, 2 a
pixel that is wanted): each piece gets windows of its own, whole inside it, and those whose crop holds no wanted pixel are not run.
`--u8` writes the maps as bytes (1 + 254 p, 0 not read) in place of the .f32 files; `--jobs FILE` (`-`: stdin) reads volumes one after
another, a line each, with the net loaded and built once, for every net of `inksdk run`, with `--crop`, `--cstride` and
`--batch` too.
24 pieces of 768 x 768 px of Paris 3, RTX 5080 Laptop, untuned: 2,874 windows of 128 in 46.1 s, 382 of 256 in 26.4 s; correlation
.955, mean difference .032, 11.7 and 10.6 % of the pixels over .5, 3.3 % on the other side of .5.

4 bits (e2m1) in the inner layers did not pass either, by a rule set beforehand, and are no setting of their own. Maps and weights of
the residual blocks (`enc`, `dec`) in 4 bits, given with `NWC_PREC_SET`; the laptop, three rounds in turn:

| against `mixed`, reading order | 192 channels and more | 96 and more |
|---|---|---|
| time | -8 % | -16 % |
| AUC, fragment 5 | +.0011 +- .0015 | -.0031 +- .0020 |
| AUC, fragment 6 | -.0007 +- .0003 | -.0012 +- .0007 |
| AUC, four Paris 4 boxes | .0000 +- .0006 | -.0005 +- .0016 |
| PHerc1585p, areas of 50 px or more held, both ways (95 % asked) | 100, 97.1 % | 100, 94.9 % |
| the same in the other layer order | 100, 96.7 % | 99.2, 89.8 % |

The first misses it on fragment 6 alone (no place was to be lower by over two of its own errors), and by an amount that no reader
would see; the second lifts faint spots over .5.

The tier-1 tests (`nwc test ink_timesformer ink_v8in ink_ink9um ink_ink9um_train ink_studio ink_canonical2um ink_hecate`) run shrunk nets with synthetic
weights (`ink_synth`, a hash the fixture script shares), so they download nothing. Each checks the tiles, the maps, and (where
there is a recipe) three training steps against the SDK's own code (`scripts/inksdk_fixture.py FAMILY` regenerates `lib/ink_fixture.inc`).
Parity and speed on real checkpoints are in the branch report. f32 matches PyTorch fp32 to about 1e-6 (maps: 1 uint8 level for
ink9um). `NWC_GEMM=bf16` is within about 5e-3 of PyTorch's native autocast, at correlation 0.9998 or better.

## Hot shapes

Ranking method: each conv's MACs = Cin x Cout x 27 x voxels at its grid, for one P512 forward patch (ultra and wind96 are the main contributors; the ultra up-conv expansions dominate). Bytes = fp16-equivalent input + output activation traffic per conv (Cin + Cout) x voxels x 2 B. Numbers are rounded estimates from the layer lists above, not measured.

Ranked by total MACs across nets (voxels per step = grid voxels for one conv at one 512^3 patch; "voxels/step" is the conv's output grid):

1. 32 -> 32 k3 s1 @512^3 (134.2M voxels/step). MACs ~22 T (ultra e0a, e0b, d0b, head; wind96 L0 conv and dec0). Bytes ~ 0.5 GB per tensor, largest activation traffic of any shape.
2. 64 -> 256 k3 s1 @256^3 (16.8M voxels/step). MACs ~7.4 T (ultra u0 expansion before unfold). Output 256 ch = large write.
3. 256 -> 64 k3 s1 @256^3 (16.8M). MACs ~7.4 T (ultra e1a).
4. 64 -> 64 k3 s1 @256^3 (16.8M). MACs ~7.4 T total (ultra e1b, d1b; wind96 L1 x2).
5. 128 -> 64 k3 s1 @256^3 (16.8M). MACs ~3.7 T (ultra d1a).
6. 512 -> 96 k3 s1 @128^3 (2.1M). MACs ~2.8 T (ultra e2a).
7. 96 -> 512 k3 s1 @128^3 (2.1M). MACs ~2.8 T (ultra u1 expansion).
8. 16 -> 16 k3 s1 @512^3 (134.2M). MACs ~1.9 T across ift3 L0 convs (6912 MAC/voxel); bytes ~4 GB per tensor at 16 ch, the highest bytes/MAC ratio on this list (memory-bound).

Next in line: 64 -> 32 k3 @512^3 (ultra d0a, 2.5 T); 96 -> 96 k3 @128^3 (ultra e2b, d2b; wind96 L2 x2, ~1.0 T per pair); 1024 -> 128 k3 @64^3 (ultra e3a, ~0.9 T); 128 -> 768 k3 @64^3 (ultra u2, ~0.7 T); 192 -> 96 k3 @128^3 (ultra d2a, ~1.0 T); 128 -> 128 k3 @64^3 (wind96 and ultra L3, ~0.1 T each).

Lowest priority by MACs but many calls: 192 -> 192 k3 @16^3 (ultra R1-R8, 16 convs at ~4.1 G MACs each; wind96 bottleneck, ViT-free). Attention / GEMM shapes (dinovol 480-wide, dino-train 192 bottleneck, vwt 192-wide axial, TimeSformer dim 512) are separate kernels and are not ranked here.

## Ops nwc lacks (merged)

- Block-scaled low-precision storage and compute: MX-fp4 e2m1 with ue8m0 per 32-channel block (activations and weights), MX-fp8 inputs, stochastic rounding on activation/optimizer gradients, tensor-core fp4 GEMM, bf16 residual stream carried beside the MX copy, packed-weight masking; widths must be multiples of 32 for packed kernels.
- 3^3 conv with fused trilinear-up + concat (wind96/ift3), and up-conv expansion to 8*w followed by depth-to-space unfold (ultra).
- Space-to-depth fold and depth-to-space unfold as MX-block copies; no stride-2 conv or pooling in ultra; stride-2 conv with GN in wind96/ift3 and ResEnc nets; AvgPool3d skip (surfrecto, gambiarra); 2x2x2 block-mean pool and pixel shuffle (papyrus, vwt).
- Normalization: GroupNorm with frozen / per-window / calibrated stats (--gn-frozen) and slab/ema/ws variants; InstanceNorm3d (affine, fused one-pass); BatchNorm folded; channel LayerNorm (vwt, villawind, dinovol); weight standardisation with learned per-channel gain and its backward (ultra); learned scalar residual scale folded into the second conv.
- Activations: LeakyReLU (0.01), GELU exact (erf) and tanh, SiLU, ReLU-on-read with MX4 sign-bit clearing (ultra), softplus + cumsum (monotone phase head).
- Upsampling: ConvTranspose3d k2 s2, trilinear and bilinear align_corners=False, nearest-init upsampling, convT2d; pixelshuffle (3D).
- Attention: flash attention (SIMT, no SxS) with QK-norm, RoPE, 3D mixed RoPE, PEG, PoPE, relative-distance bias axial attention (ray and transverse), radial ray-gather attention, deformable multi-scale 3D attention, masked cross-attention (Mask2Former), QK-LN, softmax over a spatial axis (depth) with fp32 cast, depth-max and depth-attention fusion (Hecate, Reader V3, ink9um), 3D sine PE, registers and CLS tokens, layer scale, SwiGLU, token masking (MAE).
- Optimisers: Muon (Newton-Schulz on conv/linear matrices, NorMuon), adaptive Muon with DoG step size and autocool, AdamW, SGD nesterov, EMA and EMA teacher weight sets (TEMA 0.994), wsd / cosine-warmup schedules.
- Losses: soft-BCE on cos/sin phasors and on prob254 soft targets, label-smoothed DC+BCE and DC+CE, set-softmax CE (-log sum over class set S with per-voxel bitmask), 16-bin masked grey CE, nn^T normal loss from phase gradient, count/density loss, wind4 min-over-4-gauges loss, shift-invariant phase loss, shell and multiview consistency losses, masked multi-scale MSE with validity mask, 1-R^2 geometry regression, gradient-RMS balancer, MedialSurfaceRecall (soft-skeleton), SupCon with EMA keys, variance hinge, DINO centring and sharpening, Sinkhorn-Knopp, KoLeo, iBOT per-token CE, PSNR-gain loss with Laplace-style uncertainty, per-source ink weights and pseudo-label masks.
- Training-side ops: masked-cell skipping (all-masked tiles zeroed at every level), z-slab training with recompute / host-offload (arena planner), arena gradient summing across windows, degradation-augmentation recipes on GPU, point-wise embedding gather/scatter, per-window trilinear gather from grids, ray-aligned slab resampling, unit-norm readouts, frozen-teacher tap injection (gnet_tap / gnet_tap_grad).
- Inference-side ops: p1/p99 percentile and histogram-based robust normalization, robust MAD normalization, Gaussian blend and separable ramp blend, 8x flip TTA, fixed u8 expand input op, depth-max pooling, maxpool2d k3 s2, pooled-max over cells, argmax / logsumexp over queries.

### 29. scrollsr (2x CT super-resolution)
- Input: a z-scored tile and its 5-term difference-of-Gaussians (sigmas 0.6 1.2 2.5 5.0, separable, replicate padding:
  nt_pad_mode NT_PAD_BORDER), 2 channels. ConvBlock3D (conv3 GN8 SiLU x 2) at c, 2c, 4c with 2^3 average pools; decoder
  trilinear 2x + concat at 2c, c; head trilinear 2x (or conv3 to 8c + voxel shuffle) into a ConvBlock3D at c, a 1^3 conv to 1,
  plus the input trilinear-upsampled. Checkpoints r7_lite16 (c 16), r7_lite32 (32), r7_clean and r10_v3_surfanom (48) load
  by name (NET_PT); `scrollsr upscale IN OUT` is upscale_volume (Hann overlap-add of 96^3 tiles, overlap 24), zarr to zarr.
