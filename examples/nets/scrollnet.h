/* scrollsr's graph and configuration (scrollsr.c has the description), shared with sr2's SR2_MEAN=scrollsr: the parameters' names are the
   state dict's, so a checkpoint of either loads in both. After net.h. */
#pragma once
static struct {
    int init, base, in_ch, shuffle, res, up2_blocks, up2_skip, scale;
} SC;

/* a number or boolean of the JSON object text j (no nesting needed: the config is flat) */
static int jval(const char *j, const char *key, int def)
{
    char k[64];
    snprintf(k, sizeof k, "\"%s\"", key);
    const char *p = j ? strstr(j, k) : nullptr;
    if (!p || !(p = strchr(p + strlen(k), ':'))) return def;
    while (*++p == ' ') {}
    return !strncmp(p, "true", 4) ? 1 : !strncmp(p, "false", 5) ? 0 : *p == '-' || (*p >= '0' && *p <= '9') ? atoi(p) : def;
}
static void ssr_cfg(void)
{
    if (SC.init) return;
    SC.init = 1;
    const char *f = getenv("NET_PT") && *getenv("NET_PT") ? getenv("NET_PT") : getenv("SSR_INIT");   /* (SSR_INIT: train's init, its config too) */
    char *j = f && *f ? nt_pt_json(f, "config") : nullptr;
    if (f && *f && !j) fprintf(stderr, "scrollsr: %s has no config; defaults\n", f);
    SC.base = jval(j, "base_ch", getenv("SSR_BASE") ? atoi(getenv("SSR_BASE")) : 48);
    SC.in_ch = jval(j, "in_ch", jval(j, "use_dog", 1) ? 2 : 1);
    const char *h = j ? strstr(j, "\"head\"") : nullptr;
    SC.shuffle = h ? strstr(h, "\"shuffle\"") == strchr(h + 6, '"') : getenv("SSR_HEAD") && !strcmp(getenv("SSR_HEAD"), "shuffle");
    SC.res = jval(j, "res_block", 0), SC.up2_blocks = jval(j, "up2_blocks", 1), SC.up2_skip = jval(j, "up2_skip", 0);
    SC.scale = getenv("SSR_SCALE") ? atoi(getenv("SSR_SCALE")) : jval(j, "scale", 2);   /* (SSR_SCALE first: sr4 from a 2x checkpoint) */
    if (SC.scale != 2 && SC.scale != 4) fprintf(stderr, "scrollsr: scale %d (2 or 4)\n", SC.scale), exit(2);
    free(j);
}

/* ---- named parameters (the state dict's) ---- */
static nt ss_par(const char *pre, const char *what, int rank, const int64_t *sh, int init, double a)
{
    char n[96];
    snprintf(n, sizeof n, "%s.%s", pre, what);
    NP.name = n;
    return par(rank, sh, init, a);
}
static nt ss_conv(nt x, const char *pre, int64_t co, int k, int b)
{
    const int64_t ci = nt_dim(x, 1);
    nt w = ss_par(pre, "weight", 5, (int64_t[]){co, ci, k, k, k}, I_HE, (double)(ci * k * k * k));
    const int p = k / 2, s[3] = {1, 1, 1}, pp[3] = {p, p, p};
    nt y = nt_conv(x, w, s, pp, nullptr, 1);
    return b ? nt_add(y, chan(ss_par(pre, "bias", 1, (int64_t[]){co}, I_ZERO, 0), y)) : y;
}
static nt ss_gn(nt x, const char *pre)
{
    const int64_t c = nt_dim(x, 1);
    int g = 8 < c ? 8 : (int)c;
    while (c % g) g--;
    nt w = ss_par(pre, "weight", 1, (int64_t[]){c}, I_ONE, 0), b = ss_par(pre, "bias", 1, (int64_t[]){c}, I_ZERO, 0);
    return nt_group_norm(x, g, w, b, 1e-5);
}
/* ConvBlock3D: block.0 conv3, block.1 GN, SiLU, block.3 conv3, block.4 GN, SiLU (+ skip) */
static nt ss_block(nt x, const char *pre, int64_t co, int res)
{
    char n[64];
    snprintf(n, sizeof n, "%s.block.0", pre);
    nt y = ss_conv(x, n, co, 3, 1);
    snprintf(n, sizeof n, "%s.block.1", pre);
    y = nt_silu(ss_gn(y, n));
    snprintf(n, sizeof n, "%s.block.3", pre);
    y = ss_conv(y, n, co, 3, 1);
    snprintf(n, sizeof n, "%s.block.4", pre);
    y = nt_silu(ss_gn(y, n));
    if (!res) return y;
    if (nt_dim(x, 1) == co) return nt_add(y, x);
    snprintf(n, sizeof n, "%s.skip", pre);
    return nt_add(y, ss_conv(x, n, co, 1, 0));
}

/* ---- the DoG input filter (DoGSharpen): 2.981 x - 3.092 G0.6 x + 0.928 G1.2 x + 0.153 G2.5 x + 0.174 G5.0 x, each G a
   separable blur along D, H, W of radius ceil(3.5 sigma), replicate-padded; elementwise (f32 in every precision mode) ---- */
static const double DOG_S[4] = {0.6, 1.2, 2.5, 5.0}, DOG_C[5] = {2.981, -3.092, 0.928, 0.153, 0.174};
static nt ss_blur(nt v, double sigma)
{
    const int r = (int)ceil(3.5 * sigma), K = 2 * r + 1;
    float k[64], sum = 0;
    for (int i = 0; i < K; i++) {   /* (in f32, as torch computes it) */
        const float t = (float)(i - r) / (float)sigma;
        sum += k[i] = expf(-0.5f * t * t);
    }
    for (int ax = 2; ax < 5; ax++) {
        int64_t lo[5] = {0}, hi[5] = {0}, st[5] = {0}, sp[5];
        lo[ax] = hi[ax] = r;
        nt p = nt_pad_mode(v, lo, hi, NT_PAD_BORDER), acc = nullptr;
        for (int d = 0; d < 5; d++) sp[d] = nt_dim(v, d);
        for (int i = 0; i < K; i++) {
            st[ax] = i, sp[ax] = i + nt_dim(v, ax);
            nt term = nt_mul(nt_slice(p, st, sp), nt_const((double)(k[i] / sum)));
            acc = acc ? nt_add(acc, term) : term;
        }
        v = acc;
    }
    return v;
}
static nt ss_dog(nt x)
{
    nt o = nt_mul(x, nt_const(DOG_C[0]));
    for (int i = 0; i < 4; i++) o = nt_add(o, nt_mul(ss_blur(x, DOG_S[i]), nt_const(DOG_C[1 + i])));
    return o;
}

static nt ss_up2(nt x)
{
    return nt_upsample_linear(x, (int64_t[]){2 * nt_dim(x, 2), 2 * nt_dim(x, 3), 2 * nt_dim(x, 4)}, 0);
}
static nt ss_cat2(nt a, nt b) { return nt_concat(2, (nt[]){a, b}, 1); }

static nt SSR_HF;   /* (the last ssr_forward's features before "out", [B][base][..]: what a generative stage is conditioned on) */
static nt ssr_forward(nt x)
{
    ssr_cfg();
    const int64_t c = SC.base;
    const int two[3] = {2, 2, 2};
    nt in = SC.in_ch == 2 ? ss_cat2(x, ss_dog(x)) : x;
    nt s1 = ss_block(in, "e1", c, SC.res);
    nt s2 = ss_block(nt_avg_pool(s1, two, nullptr, nullptr), "e2", 2 * c, SC.res);
    nt b = ss_block(nt_avg_pool(s2, two, nullptr, nullptr), "e3", 4 * c, SC.res);
    nt u2 = ss_block(ss_cat2(ss_up2(b), s2), "d2", 2 * c, SC.res);
    nt u1 = ss_block(ss_cat2(ss_up2(u2), s1), "d1", c, SC.res);
    nt base = SC.scale == 4 ? nt_upsample_linear(x, (int64_t[]){4 * nt_dim(x, 2), 4 * nt_dim(x, 3), 4 * nt_dim(x, 4)}, 0) : ss_up2(x);
    nt e = SC.shuffle ? nt_pixel_shuffle(ss_conv(u1, "expand", 8 * c, 3, 1), two) : ss_up2(u1);
    if (SC.up2_skip) e = ss_cat2(e, ss_up2(in));
    nt u = ss_block(e, "up2", c, SC.res);
    for (int i = 1; i < SC.up2_blocks; i++) {
        char n[32];
        snprintf(n, sizeof n, "up2_extra.%d", i - 1);
        u = ss_block(u, n, c, 1);
    }
    if (SC.scale == 4) {   /* (sr4: a second 2x stage of the same form, "up4"; its skip the input at 4x) */
        nt e4 = SC.shuffle ? nt_pixel_shuffle(ss_conv(u, "expand4", 8 * c, 3, 1), two) : ss_up2(u);
        if (SC.up2_skip) e4 = ss_cat2(e4, ss_up2(ss_up2(in)));
        u = ss_block(e4, "up4", c, SC.res);
    }
    SSR_HF = u;
    return nt_add(base, ss_conv(u, "out", 1, 1, 1));
}
