/* nwc's precision table, version 2: NWC_PREC=auto's choice per calibrated net (prec.c tab_line).
   One string a net and mode: "name mode signature sites choice [@device]", the signature the graph's or (batch-invariant, the
   GEMM sites left out) the sites' (prec.c site_sig), the choice one character a site (f f32, b bf16, 8
   fp8, 4 mx4; prec.c's header); @device (nwc_dev_key) for that GPU only, taken over a line naming none. The lines naming none were made by scripts/preccal.sh (NWC_PREC=search over examples/nets, NET_PRETRAIN=200, untuned, once; RTX PRO
   4500 Blackwell, 2026-12-09, NWC_PREC_K 10; ufsm_tiny and ift3 the bf16 baseline: their choices were not 3% faster than it,
   NWC_PREC_CONFIRM) and scripts/prectab.py --inc; a net whose graph changes, or one not here, falls back
   to the rules until it is calibrated again. */
    "ufsm_tiny infer 667f8caf4d4acf29 50 fbffbffffbffbffffbffbffffbffbffbffbffbffbffbffbffb",
    "ufsm_tiny train abd88a7623192e10 79 fbffbffffbffbffffbffbffffbffbffbffbffbffbffbffbffbfffffffffffffffffffffffffffff",
    "ift3 infer 0ac6aac92225845f 89 fbffbffffbffbffffbffbffffbffbffffbffbffffbffbfffbfbfbffbffbffbffbffbffbffbffbffbffbffbffb",
    "ift3 train e8a1e8670b5b140e 140 fbffbffffbffbffffbffbffffbffbffffbffbffffbffbfffbfbfbffbffbffbffbffbffbffbffbffbffbffbffbfffffffffffffffffffffffffffffffffffffffffffffffffff",
    "papyrus infer bcc9274b8b28ec39 50 b8bf8bbbf8bf8bbbf8bf8bbbf8bf8bb8bf8bb8bf8bb8bf8bfb",
    "papyrus train db5bd786b317ad70 79 444444444444444444444444444444444444444444444444fb44444444444444444444444444444",
    "restore infer 51af350b5d14ee71 78 b8bf8bbbf8bf8bbbf8bf8bbbf8bf8bbbf8bf8bbbf8bf8bb8bf8bb8bf8bb8bf8bb8bf8bb8bf8bfb",
    "restore train a6860b9c022f8fee 123 4444444444444444444444444444444444444444444444444444444444444444444444444444fb444444444444444444444444444444444444444444444",
    "wind96 infer 23acafdf009f1b2c 78 b8bf8bbbf8bf8bbbf8bf8bbbf8bf8bbbf8bf8bbbf8bf8bb8bf8bb8bf8bb8bf8bb8bf8bb8bf8bfb",
    "wind96 train 93affa61df030b33 123 4444444444444444444444444444444444444444444444444444444444444444444444444444fb444444444444444444444444444444444444444444444",
    "dino_train infer ade695f088d9a820 78 b8bf8bbbf8bf8bbbf8bf8bbbf8bf8bbbf8bf8bbbf8bf8bb8bf8bb8bf8bb8bf8bb8bf8bb8bf8bfb",
    "dino_train train e32bd504dd597e31 123 4444444444444444444444444444444444444444444444444444444444444444444444444444fb444444444444444444444444444444444444444444444",
    "ultra infer 801eda62d0aa6a20 90 8888888888888888888888888888888888888888888888888888888888888888888888888888888888888888fb",
    "ultra train 7120052e3c5f5b66 134 4444444444444444444444444444444444444444444444444444444444444444444444444444444444444444fb44444444444444444444444444444444444444444444",
    "vwt train b06d73cda5616e5b 42 444444444444444444444444444444444444444444",
    /* the winding surface model (examples/winding.c, atlas.pt, 96^3; RTX 5060 Ti, 2026-12-10): the bf16 baseline, any device.
       Training: no candidate both within k=10 and 3% faster (post-norm fp8 passed, 453 against 459 ms); the rules' mx4 ran no
       faster (492 against 495 ms) and lost the loss trajectory (step 32: 1.44 against f32's 0.83, bf16's 0.82). Inference: fp8
       deviates 25x bf16's 8.2e-3, mx4 88x; post-norm fp8 passes (4.2e-2) but is 1.2% faster (the backbone's GEMMs are
       not sites: there is no block-scaled GEMM). Again at mcc 6465f26 with the attention sites counted (new signatures):
       training bf16 321 ms, mx4 312 (deviation 1.8, over); inference bf16 121 ms, fp8 109 (25x), mx4 103 (89x), both over.
       Training again (mcc 061c092, the block-scaled wgrad firing, a new signature): bf16 329 ms, mx4 297 (deviation 1.8, over) */
    "winding train ccbb175cc11f5d5f 313 fbfbfbfbffbfbfbfbffbfbfbfbffbfbbbbbbbbbbbfbffbfbfbfbffbffbffbfbffbffbffbfbfbffbffbffbfbfbffbffbffbfbffbffbfbffbfbffbffbffbfbfbffbffbfbffbffbfbfbffbffbfbbbbbbbbbbbbbbbbbbbbbbbbfbfbfbfbffbffbfbfbfbfbfbfbfbffbffbfbfbfbfbfbfbfbffbffbfbfbfbfbffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
    "winding infer ba416522144f60ca 237 fbfbfbfbffbfbfbfbffbfbfbfbffbfbbbbbbbbbbbfbffbfbfbfbffbffbffbfbffbffbffbfbfbffbffbffbfbfbffbffbffbfbffbffbfbffbfbffbffbffbfbfbffbffbfbffbffbfbfbffbffbfbbbbbbbbbbbbbbbbbbbbbbbbfbfbfbfbffbffbfbfbfbfbfbfbfbffbffbfbfbfbfbfbfbfbffbffbfbfbfbfb",
    /* dinovol and dinovol_vit (RTX 5060 Ti): dinovol's training mx4 throughout (mcc 061c092, the block-scaled wgrad firing
       again: 363 against bf16's 408 ms, x1.12, within the bound); dinovol_vit's training the bf16 baseline (mx4 within the
       bound, 2.9e-4, but 702 against 683 ms: GEMM-bound, its GEMMs not yet searched). dinovol inference: fp8 storage with bf16 weights passes (0.196) but 117 against 112 ms */
    "dinovol infer 7ad81c5b28850a8f 72 fbfbffbffffbffbffbffbffffbffbffbffbffffbffbffbbbbbbbbbbbfbffbffbfbfbfbfb @a30eb6911fe35ea3",
    "dinovol train 724f072d2f92756e 107 44444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444 @a30eb6911fe35ea3",
    "dinovol_vit infer 43ba2fc8f8ef6707 75 fbbbbbbbbbbbbbbbbbbbbbbbbfbbbbbbbbbbbbbbbbbbbbbbbbfbbbbbbbbbbbbbbbbbbbbbbbb @a30eb6911fe35ea3",
    "dinovol_vit train 6a84c6c6e53e93c7 77 fbbbbbbbbbbbbbbbbbbbbbbbbfbbbbbbbbbbbbbbbbbbbbbbbbfbbbbbbbbbbbbbbbbbbbbbbbbff @a30eb6911fe35ea3",
    /* RTX 5060 Ti (forlindesk2, 2026-12-10, mcc 23fe540): the training choices 9% faster than bf16 alone there; inference bf16 */
    "ift3 infer 0ac6aac92225845f 89 fbffbffffbffbffffbffbffffbffbffffbffbffffbffbfffbfbfbffbffbffbffbffbffbffbffbffbffbffbffb @a30eb6911fe35ea3",
    "ift3 train e8a1e8670b5b140e 140 444444444444444444444444444444444444444444444444444444444444444444444444444444444444444fb444444444444444444444444444444444444444444444444444 @a30eb6911fe35ea3",
    "ufsm_tiny infer 667f8caf4d4acf29 50 fbffbffffbffbffffbffbffffbffbffbffbffbffbffbffbffb @a30eb6911fe35ea3",
    "ufsm_tiny train abd88a7623192e10 79 444444444444444444444444444444444444444444444444fb44444444444444444444444444444 @a30eb6911fe35ea3",
