/* The DinoVol encoder with a CNN stem (ufsm src/dinovol_net.c; dinovol 'deeper' embedding): conv3 1 -> w0 + channel LN + ReLU,
   BasicBlockD stages w[0..3] at strides 1 2 2 2 (depths d[0..3]); a 1^3 conv (extra 0, patch 8) or a k = s = 2 conv (extra 1,
   patch 16) to C; CLS + 4 registers; `depth` EVA blocks (heads, axial RoPE, layer scale, SwiGLU mlp); final LN.
   Returns the patch tokens as a grid [N][C][g^3]; the stage outputs in skip[0..3]. */
static nt dv_encoder(nt x, const int *w, const int *d, int extra, int64_t C, int depth, int heads, int64_t mlp, nt *skip)
{
    nt h = nt_relu(cln(conv(x, w[0], 3, 1, 1)));
    for (int s = 0; s < 4; s++) {
        for (int b = 0; b < d[s]; b++) h = block_d(h, w[s], b == 0 && s > 0 ? 2 : 1, 0);
        skip[s] = h;
    }
    h = extra ? conv(h, C, 2, 2, 1) : conv(h, C, 1, 1, 1);
    static const float *pos;
    if (!pos) pos = grid_pos(5, nt_dim(h, 2), nt_dim(h, 3), nt_dim(h, 4));
    nt t = prepend(tokens(h), 5);
    const vit_opt o = {.heads = heads, .mlp = mlp, .swiglu = 1, .lscale = 1, .pos = pos};
    for (int b = 0; b < depth; b++) t = vit_block(t, &o);
    return untokens(drop_first(ln(t), 5), h);
}
