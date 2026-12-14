/* nwc's precision table, version 2: NWC_PREC=auto's choice per calibrated net (prec.c tab_line).
   One string a net and mode: "name mode signature sites choice [@device]", the signature the graph's or (batch-invariant, the
   GEMM sites left out) the sites' (prec.c site_sig), the choice one character a site (f f32, b bf16, 8
   fp8, 4 mx4; prec.c's header); @device (nwc_dev_key) for that GPU only, taken over a line naming none. The lines naming none were made by scripts/preccal.sh (NWC_PREC=search over examples/nets, NET_PRETRAIN=200, untuned, once; RTX PRO
   4500 Blackwell, 2026-12-09, NWC_PREC_K 10; ufsm_tiny and ift3 the bf16 baseline: their choices were not 3% faster than it,
   NWC_PREC_CONFIRM) and scripts/prectab.py --inc; a net whose graph changes, or one not here, falls back
   to the rules until it is calibrated again. */
    "ufsm_tiny infer 653b07c04b71cf4b 50 fbffbffffbffbffffbffbffffbffbffbffbffbffbffbffbffb",
    "ufsm_tiny train f50008b55a1208a4 79 fbffbffffbffbffffbffbffffbffbffbffbffbffbffbffbffbfffffffffffffffffffffffffffff",
    "ift3 infer f2e500859e09f302 89 fbffbffffbffbffffbffbffffbffbffffbffbffffbffbfffbfbfbffbffbffbffbffbffbffbffbffbffbffbffb",
    "ift3 train ea56f0fdefdc2857 140 fbffbffffbffbffffbffbffffbffbffffbffbffffbffbfffbfbfbffbffbffbffbffbffbffbffbffbffbffbffbfffffffffffffffffffffffffffffffffffffffffffffffffff",
    "papyrus infer 200c85f0acea3c9b 50 b8bf8bbbf8bf8bbbf8bf8bbbf8bf8bb8bf8bb8bf8bb8bf8bfb",
    "papyrus train c23a3f0186d1e154 79 444444444444444444444444444444444444444444444444fb44444444444444444444444444444",
    "restore infer d97a7075364d5f4c 78 b8bf8bbbf8bf8bbbf8bf8bbbf8bf8bbbf8bf8bbbf8bf8bb8bf8bb8bf8bb8bf8bb8bf8bb8bf8bfb",
    "restore train 29f2730fc4bea6eb 123 4444444444444444444444444444444444444444444444444444444444444444444444444444fb444444444444444444444444444444444444444444444",
    "wind96 infer 7c01e4d3ace4cced 78 b8bf8bbbf8bf8bbbf8bf8bbbf8bf8bbbf8bf8bbbf8bf8bb8bf8bb8bf8bb8bf8bb8bf8bb8bf8bfb",
    "wind96 train feb0536d93cf341a 123 4444444444444444444444444444444444444444444444444444444444444444444444444444fb444444444444444444444444444444444444444444444",
    "dino_train infer 54699f92e86a037e 103 fbffbffffbffbffffbffbffffbffbffffbffbffffbffbfbbbbbbbbbbbbbfbffbfbbbfbffbfbbbfbffbfbbbfbffbfbbbfbffbffb",
    "dino_train train 7a526f857f0f4809 179 44444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444fb4444444444444444444444444444444444444444444444444444444444444444444444444444 @a30eb6911fe35ea3",
    "ultra infer 5415155b5d4d4ecb 90 8888888888888888888888888888888888888888888888888888888888888888888888888888888888888888fb",
    "ultra train bc2af757fc12baf8 134 4444444444444444444444444444444444444444444444444444444444444444444444444444444444444444fb44444444444444444444444444444444444444444444",
    /* ultra train's current graph (examples/ultra_train, 128^3, 212 sites, signature 6156cb463ec16bcf): no line, the rules.
       Per-level fp8 / mx4 screens over auto (RTX 5060 Ti, 2026-12-11, 12 steps) saved at 128^3 (fp8 -12..-16%, mx4 -24%),
       64^3 (-16%, -22%), 32^3 (-8%, -9%); 16^3 and coarser nothing. 128^3 fp8 over 500 real-data steps (ultra's accept rule,
       docs/internals.md): -15.0% kernel time (82137 against auto's 96588 ms), but its 100-step mean losses against f32
       (+0.90, +0.18, +0.14, -0.49, +0.11%) exceed auto's (-0.25, +0.12, -0.17, -0.20, -0.40%) in blocks 1, 2 and 4: out.
       At 33 steps, its activations alone (8....) save 6.3% and drift 1.4x auto; its gradients alone (.8...) drift within
       auto's but save 4.1% */
    /* ink (examples/inksdk, RTX 5060 Ti, 2026-12-11): no lines; auto runs the rules. hecate@2.4um (109x768x768 crop) with fp8
       activations per level over auto, float maps against f32: no level within max |dp| 0.05 (62x64x64 0.151, 31x32x32 0.166,
       16^3 0.148, 8^3 0.062; auto 0.022), mask@0.5 flips 0.18-0.65% against auto's 0.10%; kernel time -5.4, -5.9, -3.7,
       -0.1%, all levels -15.0% (auto 5972 ms). reader-v3 (27x512x512): no level 5% faster (the 2.5M-voxel level 19% slower) */
    /* vwt train (RTX PRO 4500 32 GB, 2026-12-10, wf/prec7 40980b3; its graph grew to 208 sites, the old 42-site line
       orphaned): mx4 throughout, the search's 335.6 ms against its f32 397.2, deviation 5.8e-3 (f32 against itself 7.1e-4,
       k=10); benched 348.9 ms a step against the bf16 baseline's 370.0 */
    "vwt train 718a60e43787e6a3 208 4444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444",
    /* the winding surface model (examples/winding.c, atlas.pt, 96^3; RTX 5060 Ti, 2026-12-10): the bf16 baseline, any device.
       Training: no candidate both within k=10 and 3% faster (post-norm fp8 passed, 453 against 459 ms); the rules' mx4 ran no
       faster (492 against 495 ms) and lost the loss trajectory (step 32: 1.44 against f32's 0.83, bf16's 0.82). Inference: fp8
       deviates 25x bf16's 8.2e-3, mx4 88x; post-norm fp8 passes (4.2e-2) but is 1.2% faster (the backbone's GEMMs are
       not sites: there is no block-scaled GEMM). Again at mcc 6465f26 with the attention sites counted (new signatures):
       training bf16 321 ms, mx4 312 (deviation 1.8, over); inference bf16 121 ms, fp8 109 (25x), mx4 103 (89x), both over.
       Training again (mcc 061c092, the block-scaled wgrad firing, a new signature): bf16 329 ms, mx4 297 (deviation 1.8, over) */
    "winding train ccbb175cc11f5d5f 313 fbfbfbfbffbfbfbfbffbfbfbfbffbfbbbbbbbbbbbfbffbfbfbfbffbffbffbfbffbffbffbfbfbffbffbffbfbfbffbffbffbfbffbffbfbffbfbffbffbffbfbfbffbffbfbffbffbfbfbffbffbfbbbbbbbbbbbbbbbbbbbbbbbbfbfbfbfbffbffbfbfbfbfbfbfbfbffbffbfbfbfbfbfbfbfbffbffbfbfbfbfbffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
    /* winding train at 192^3 (RTX 5060 Ti, 2026-12-11, mcc 67938e1, 866 sites): the bf16 baseline with the decoder's 192^3
       level (decoder.block0, skip0, up0: 16 sites, its activations, gradients and weights) fp8. A per-site search
       (NWC_PREC_SET, NWC_PREC_SITES): fp8 by region and level over the baseline, 6 steps each, ranked by time saved; only
       this level saved (170 ms a step; the 48^3-and-coarser and 96^3 levels none, the encoder's 192^3 30 ms, the heads' none).
       33 steps on real data (/data/ct-det/par) against f32: mean deviation over steps 12-32 0.020 (the baseline's own 0.027),
       step 32 1.121 against f32's 1.101; with the encoder's 192^3 level as well 0.064, out. Kernel time 6585 against
       7062 ms (-6.7%). fp8 throughout (88888): 0.080; the old corpus rule (48484): 0.55 */
    "winding train ccbb175cc11f5d5f 866 fbfbfbfbffbfbfbfbffbfbfbfbffbfbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbfbffbfbfbfbffbffbffbfbffbffbffbfbfbffbffbffbfbf8888888888888fbffbfbffbfbfbbbfbffbffbfbfbffbffbfbffbffbfbfbfbbbfbffbfbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbfbbbbbfbfbfbffbffbfbfbfbfbbbfbfbfbffbffbfbfbfbfbbbfbfbfbffbffbfbfbfbfbfffffffffffffffffffffffffffffffffbbfbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbfffffffffffffff888ffffffffffffffffffffffffbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    "winding infer ba416522144f60ca 237 fbfbfbfbffbfbfbfbffbfbfbfbffbfbbbbbbbbbbbfbffbfbfbfbffbffbffbfbffbffbffbfbfbffbffbffbfbfbffbffbffbfbffbffbfbffbfbffbffbffbfbfbffbffbfbffbffbfbfbffbffbfbbbbbbbbbbbbbbbbbbbbbbbbfbfbfbfbffbffbfbfbfbfbfbfbfbffbffbfbfbfbfbfbfbfbffbffbfbfbfbfb",
    /* winding inference at 192^3 (RTX 5060 Ti, 2026-12-11, mcc eb2b463, wf/fp8inf's fp8 kernels): the old choice (activations f32,
       weights bf16) with the UNet decoder's 192^3 level, its 64-channel residual adds and the heads fp8 (43 sites: add1b's dh1928),
       for the three graphs winding infer compiles: --ref's (432 sites; it matched the line above only through the GEMM-less
       fallback) and --discover's encoder (228) and decoder (433, aff_proj's act one more: it matched nothing and ran the unchecked
       rules). Accepted by sheet discovery against the old choice on a real cube (scripts/sheetcmp.py: /data/ct-det/par, 15 sheets
       both, max phase diff 0.078, surface p95 0.286 voxel, 99.42% within 1 voxel; f32 against auto 0.287 / 99.23%) and kernel time
       on --ref's graph: 1996.9 against 2214.6 ms (-9.8%), step 736.9 against 834.2 ms (-11.7%), live peak 5138 against 6936 MB
       (-1798 MB). Normals (scripts/normflip.py): 86 of 7.1M voxels flip against the old choice, 8 within a voxel of the surface;
       none against the f32 reference's surface. pts_r2 against /data/ct-det/par: rel 2.97e-2 (old 2.82e-2) */
    "winding infer ba416522144f60ca 432 fbfbfbfbffbfbfbfbffbfbfbfbffbfbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbfbffbfbfbfbffbffbffbfbffbffbffbfbfbffbffbffbfbf8888888888888888fb888fbfbfbbb88888888fb8888888888888888fbfbfbbbfbffbfbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbfbbbbbfbfbfbffbffbfbfbfbfbbbfbfbfbffbffbfbfbfbfbbbfbfbfbffbffbfbfbfbfb",
    "winding infer 679530e642c1fad9 433 fbfbfbfbffbfbfbfbffbfbfbfbffbfbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbfbffbfbfbfbffbffbffbfbffbffbffbfbfbffbffbffbfbf8888888888888888fb888fbfbfbbb88888888fb8888888888888888fbfbfbbbfbffbfbfbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbfbbbbbfbfbfbffbffbfbfbfbfbbbfbfbfbffbffbfbfbfbfbbbfbfbfbffbffbfbfbfbfb",
    "winding infer 231b59d9b6081604 228 fbfbfbfbffbfbfbfbffbfbfbfbffbfbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbfbffbfbfbfbffbffbffbfbffbffbffbfbfbffbffbffbfbf8888888888888888fb888fbfbfbbb88888888fb8888888888888888fbfbf",
    /* dinovol and dinovol_vit (RTX 5060 Ti): dinovol's training mx4 throughout (mcc 061c092, the block-scaled wgrad firing
       again: 363 against bf16's 408 ms, x1.12, within the bound); dinovol_vit's training the bf16 baseline (mx4 within the
       bound, 2.9e-4, but 702 against 683 ms: GEMM-bound, its GEMMs not yet searched). dinovol inference: fp8 storage with bf16 weights passes (0.196) but 117 against 112 ms */
    "dinovol infer 7ad81c5b28850a8f 72 fbfbffbffffbffbffbffbffffbffbffbffbffffbffbffbbbbbbbbbbbfbffbffbfbfbfbfb @a30eb6911fe35ea3",
    "dinovol train 724f072d2f92756e 107 44444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444 @a30eb6911fe35ea3",
    "dinovol_vit infer 43ba2fc8f8ef6707 75 fbbbbbbbbbbbbbbbbbbbbbbbbfbbbbbbbbbbbbbbbbbbbbbbbbfbbbbbbbbbbbbbbbbbbbbbbbb @a30eb6911fe35ea3",
    /* (dinovol_vit infer's own graph: 121 sites, its attention and GEMMs sites, which the line above - since serving a graph of its
       training step through the GEMMs' fallback - no longer matches; orphaned on this device, NWC_PREC_STRICT failed every gate
       smoke that put it on a 5060 Ti. The same choice, the input f32 and every weight bf16, at the site signature its 64^3 smoke
       and 96^3 graphs share) */
    "dinovol_vit infer 2755f0488ce6a63c 121 fbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb @a30eb6911fe35ea3",
    "dinovol_vit train 6a84c6c6e53e93c7 77 fbbbbbbbbbbbbbbbbbbbbbbbbfbbbbbbbbbbbbbbbbbbbbbbbbfbbbbbbbbbbbbbbbbbbbbbbbbff @a30eb6911fe35ea3",
    /* RTX 5060 Ti (forlindesk2, 2026-12-10, mcc 23fe540): the training choices 9% faster than bf16 alone there; inference bf16 */
    "ift3 infer f2e500859e09f302 89 fbffbffffbffbffffbffbffffbffbffffbffbffffbffbfffbfbfbffbffbffbffbffbffbffbffbffbffbffbffb @a30eb6911fe35ea3",
    "ift3 train ea56f0fdefdc2857 140 444444444444444444444444444444444444444444444444444444444444444444444444444444444444444fb444444444444444444444444444444444444444444444444444 @a30eb6911fe35ea3",
    "ufsm_tiny infer 653b07c04b71cf4b 50 fbffbffffbffbffffbffbffffbffbffbffbffbffbffbffbffb @a30eb6911fe35ea3",
    "ufsm_tiny train f50008b55a1208a4 79 444444444444444444444444444444444444444444444444fb44444444444444444444444444444 @a30eb6911fe35ea3",
    /* the U-Nets with the 2x upsamples as shifted reads (lib/ops.c up2, NWC_UP_FUSE=1): each line above of dino_train,
       ift3, papyrus, restore, ufsm_tiny, vwt and wind96 keyed for that graph - its matmuls' GEMM sites gone, the concat's stored input
       now staged, a mapred data gradient a site - each site's format carried over by aligning the two graphs' site lists (kind,
       op, shape, parameter), a new site taking its nearest aligned site of its kind. Not the default yet: the training steps ran 6-27% slower (the
       upsample fused into the convs' staging is recomputed in the forward and the weight gradient; inference 4-10% faster) */
    "dino_train train 3182d8cccfa7e917 154 44444444444444444444444444444444444444444444444444444444444444444444444444444444444444fb444444444444444444444444444444444444444444444444444444444444444444 @a30eb6911fe35ea3",
    "dino_train infer 2cbbfa676d5845b0 88 fbffbffffbffbffffbffbffffbffbffffbffbffffbffbfbbbbbbbbbbfbffbffbffbffbffbffbffbffbffbffb",
    "ift3 train c9562607ed85f193 146 fbffbffffbffbffffbffbffffbffbffffbffbffffbffbfffbfbfbffbffbffbffbffbffbffbffbffbffbffbffbfffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
    "ift3 train c9562607ed85f193 146 444444444444444444444444444444444444444444444444444444444444444444444444444444444444444fb444444444444444444444444444444444444444444444444444444444 @a30eb6911fe35ea3",
    "ift3 infer 2a6a50d9ea21eb22 89 fbffbffffbffbffffbffbffffbffbffffbffbffffbffbfffbfbfbffbffbffbffbffbffbffbffbffbffbffbffb",
    "ift3 infer 2a6a50d9ea21eb22 89 fbffbffffbffbffffbffbffffbffbffffbffbffffbffbfffbfbfbffbffbffbffbffbffbffbffbffbffbffbffb @a30eb6911fe35ea3",
    "papyrus train 1ddb512ac0324822 82 444444444444444444444444444444444444444444444444fb44444444444444444444444444444444",
    "papyrus infer 701f56ece2f59e55 50 b8bf8bbbf8bf8bbbf8bf8bbbf8bf8bf8bf8bf8bf8bf8bf8bfb",
    "restore train 091e4bfc8461e371 128 4444444444444444444444444444444444444444444444444444444444444444444444444444fb44444444444444444444444444444444444444444444444444",
    "restore infer cce9d4b165a5428a 78 b8bf8bbbf8bf8bbbf8bf8bbbf8bf8bbbf8bf8bbbf8bf8bf8bf8bf8bf8bf8bf8bf8bf8bf8bf8bfb",
    "ufsm_tiny train 25f1101d431367b2 82 fbffbffffbffbffffbffbffffbffbffbffbffbffbffbffbffbffffffffffffffffffffffffffffffff",
    "ufsm_tiny train 25f1101d431367b2 82 444444444444444444444444444444444444444444444444fb44444444444444444444444444444444 @a30eb6911fe35ea3",
    "ufsm_tiny infer d1ae04b24c1625a5 50 fbffbffffbffbffffbffbffffbffbffbffbffbffbffbffbffb",
    "ufsm_tiny infer d1ae04b24c1625a5 50 fbffbffffbffbffffbffbffffbffbffbffbffbffbffbffbffb @a30eb6911fe35ea3",
    "vwt train 718a60e43787e6a3 200 44444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444",
    "wind96 train 391b98868eeeec04 128 4444444444444444444444444444444444444444444444444444444444444444444444444444fb44444444444444444444444444444444444444444444444444",
    "wind96 infer 9a79ec9c8089063b 78 b8bf8bbbf8bf8bbbf8bf8bbbf8bf8bbbf8bf8bbbf8bf8bf8bf8bf8bf8bf8bf8bf8bf8bf8bf8bfb",
