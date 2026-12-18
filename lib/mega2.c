/* mega2 (include/nt_mega2.h) */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "nt_mega2.h"

void nt_mega2_defaults(nt_mega2_cfg *c)
{
    memset(c, 0, sizeof *c);
    static const int w[6] = {16, 32, 64, 96, 128, 384};
    c->levels = 6, c->blocks = 4, c->heads = 8, c->out = 8, c->mlp = 1024, c->rope_base = 10000;
    memcpy(c->w, w, sizeof w);
    const char *e = getenv("MEGA2_WIDTHS");
    if (e && *e) {
        int n = 0;
        for (char *q = (char *)e; *q && n < 8; n++) {
            c->w[n] = (int)strtol(q, &q, 10);
            if (*q == ',') q++;
            else break;
        }
        if (n < 8 && c->w[n]) n++;
        c->levels = n;
    }
    if (getenv("MEGA2_HEADS")) c->heads = atoi(getenv("MEGA2_HEADS"));
    c->ws = getenv("MEGA2_WS") && atoi(getenv("MEGA2_WS"));
    c->cscale = getenv("MEGA2_CSCALE") && atoi(getenv("MEGA2_CSCALE"));
    c->pact = getenv("MEGA2_PACT") && atoi(getenv("MEGA2_PACT"));
    c->prenorm = getenv("MEGA2_PRENORM") && atoi(getenv("MEGA2_PRENORM"));
    c->q4 = getenv("MEGA2_Q4") ? atoi(getenv("MEGA2_Q4")) : 0;
    c->q4lv = getenv("MEGA2_Q4_LV") ? atoi(getenv("MEGA2_Q4_LV")) : 8;
    c->clip = getenv("MEGA2_CLIP") ? atof(getenv("MEGA2_CLIP")) : 0;
    c->slab = getenv("MEGA2_SLAB") ? atoi(getenv("MEGA2_SLAB")) : 0;
    c->addjoin = getenv("MEGA2_ADDJOIN") && atoi(getenv("MEGA2_ADDJOIN"));
    c->slabenc = getenv("MEGA2_SLAB_ENC") ? atoi(getenv("MEGA2_SLAB_ENC")) : 1;
}

typedef struct { nt_mega2_par par; void *ctx; const nt_mega2_cfg *c; } m2p;
static nt P(const m2p *p, int rank, const int64_t *sh, int init, double a, const char *fmt, ...)
{
    char n[96];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(n, sizeof n, fmt, ap);
    va_end(ap);
    return p->par(p->ctx, n, rank, sh, init, a);
}
static nt q4emu(nt x, int mode);
static nt chan(nt v, int rank)   /* [C] -> [1][C][1..] */
{
    int64_t s[NT_MAXDIM] = {1, nt_dim(v, 0)};
    for (int i = 2; i < rank; i++) s[i] = 1;
    return nt_reshape(v, rank, s);
}
/* conv3 (stride s) + bias, GroupNorm(8) + SiLU; names pre.c<k>.{w,b} pre.n<k>.{g,b}. Its parameters (cbs_par, in cbs' order) and
   their use (cbs_apply, padding pd: MEGA2_SLAB's slabs pad their z planes themselves) apart, so slabs share one set */
typedef struct { nt w, b, g, be, a, s; int64_t co; int l; } cbp;
static cbp cbs_par(const m2p *p, int64_t ci, int64_t co, const char *pre, int l, int k)
{
    cbp q = {.co = co, .l = l};
    q.w = P(p, 5, (int64_t[]){co, ci, 3, 3, 3}, NT_M2_HE, (double)(ci * 27), "%s.%d.c%d.w", pre, l, k);
    q.b = P(p, 1, (int64_t[]){co}, NT_M2_ZERO, 0, "%s.%d.c%d.b", pre, l, k);
    q.g = P(p, 1, (int64_t[]){co}, NT_M2_ONE, 0, "%s.%d.n%d.g", pre, l, k), q.be = P(p, 1, (int64_t[]){co}, NT_M2_ZERO, 0, "%s.%d.n%d.b", pre, l, k);
    if (p->c->pact) q.a = P(p, 1, (int64_t[]){1}, NT_M2_ONE, 0, "%s.%d.a%d", pre, l, k);
    if (p->c->cscale) q.s = P(p, 1, (int64_t[]){co}, NT_M2_ONE, 0, "%s.%d.s%d", pre, l, k);
    return q;
}
static nt cbs_w(const m2p *p, const cbp *q)
{
    nt w = q->w;
    if (p->c->ws) {   /* (weight standardisation: per output channel over its fan-in) */
        const unsigned fan = 2u | 4u | 8u | 16u;
        nt d = nt_sub(w, nt_mean(w, fan, 1));
        w = nt_mul(d, nt_rsqrt(nt_adds(nt_mean(nt_square(d), fan, 1), 1e-5)));
    }
    return w;
}
static nt cbs_post(const m2p *p, const cbp *q, nt y)   /* (y: the conv's output without its bias) */
{
    const nt_mega2_cfg *c = p->c;
    const int64_t co = q->co;
    y = nt_add(y, chan(q->b, 5));
    y = nt_silu(nt_group_norm(y, co < 8 ? (int)co : 8, q->g, q->be, 1e-5));
    if (c->pact) y = nt_min(y, nt_muls(chan(q->a, 5), c->clip > 0 ? c->clip : 6.0));
    else if (c->clip > 0) y = nt_clamp(y, -1.0, c->clip);
    if (c->cscale) y = nt_mul(y, chan(q->s, 5));
    if (c->q4 && q->l <= c->q4lv) y = q4emu(y, c->q4);
    return y;
}
static nt cbs_apply(const m2p *p, const cbp *q, nt x, int s, const int *pd)
{
    return cbs_post(p, q, nt_conv(x, cbs_w(p, q), (int[]){s, s, s}, pd, nullptr, 1));
}
static nt cbs(const m2p *p, nt x, int64_t co, int s, const char *pre, int l, int k)
{
    const cbp q = cbs_par(p, nt_dim(x, 1), co, pre, l, k);
    return cbs_apply(p, &q, x, s, (int[]){1, 1, 1});
}
static nt gn(const m2p *p, nt x, const char *fmt, int l)
{
    const int64_t C = nt_dim(x, 1);
    char gname[64], bname[64];
    snprintf(gname, sizeof gname, fmt, l, 'g'), snprintf(bname, sizeof bname, fmt, l, 'b');
    nt g = P(p, 1, (int64_t[]){C}, NT_M2_ONE, 0, "%s", gname), b = P(p, 1, (int64_t[]){C}, NT_M2_ZERO, 0, "%s", bname);
    return nt_group_norm(x, C < 8 ? (int)C : 8, g, b, 1e-5);
}
/* (MEGA2_Q4: x [N][C][D][H][W] through an emulated MX e2m1 store of its channels, blocks of b = 32 (16 where C % 32), round to
   nearest, the gradient straight through; mode 2 rotated first by a random-sign block Hadamard R = H S / sqrt(b) and back by
   R^T after: whether the rotation recovers 4-bit storage, before the kernels exist) */
static nt q4emu(nt x, int mode)
{
    const int64_t N = nt_dim(x, 0), C = nt_dim(x, 1), D = nt_dim(x, 2), H = nt_dim(x, 3), W = nt_dim(x, 4);
    const int64_t b = C % 32 ? 16 : 32;
    if (C % b) return x;
    nt t = nt_reshape(nt_permute(x, (int[]){0, 2, 3, 4, 1}), 2, (int64_t[]){N * D * H * W * (C / b), b});
    nt R = {0}, Rt = {0};
    if (mode == 2) {
        float r[32 * 32], rt[32 * 32];
        uint32_t st = 0x9e3779b9u;
        int sg[32];
        for (int i = 0; i < b; i++) st = st * 1664525u + 1013904223u, sg[i] = st >> 31 ? -1 : 1;
        for (int i = 0; i < b; i++)
            for (int j = 0; j < b; j++) {   /* (t R: row i of R is input channel i; H[i][j] = (-1)^popcount(i & j)) */
                const float h = (__builtin_popcount((unsigned)(i & j)) & 1 ? -1.0f : 1.0f) / sqrtf((float)b);
                r[i * b + j] = (float)sg[i] * h, rt[j * b + i] = (float)sg[i] * h;
            }
        R = nt_input(NT_F32, 2, (int64_t[]){b, b}, r), Rt = nt_input(NT_F32, 2, (int64_t[]){b, b}, rt);
        t = nt_matmul_f32(t, R);
    }
    if (b < 32) t = nt_pad(t, (int64_t[]){0, 0}, (int64_t[]){0, 32 - b});
    t = nt_quant(t, NT_FMT_MX4);
    if (b < 32) t = nt_slice(t, (int64_t[]){0, 0}, (int64_t[]){N * D * H * W * (C / b), b});
    if (mode == 2) t = nt_matmul_f32(t, Rt);
    return nt_permute(nt_reshape(t, 5, (int64_t[]){N, D, H, W, C}), (int[]){0, 4, 1, 2, 3});
}
static nt zsl(nt x, int64_t a, int64_t b)   /* planes [a, b) of axis 2 */
{
    int64_t lo[5] = {0, 0, a, 0, 0}, hi[5] = {nt_dim(x, 0), nt_dim(x, 1), b, nt_dim(x, 3), nt_dim(x, 4)};
    return a == 0 && b == nt_dim(x, 2) ? x : nt_slice(x, lo, hi);
}
static nt zpad(nt x, int64_t lo, int64_t hi)   /* zero planes before and after along axis 2 */
{
    return !lo && !hi ? x : nt_pad(x, (int64_t[]){0, 0, lo, 0, 0}, (int64_t[]){0, 0, hi, 0, 0});
}
/* MEGA2_ADDJOIN: level 1's output projected to w[0] channels by a 1x1 conv at its own resolution (linear: it commutes with the
   upsample, an eighth of the work), for level 0's join u + skip: no 48-channel concat at full resolution, its first conv 16 -> 16 */
static nt proj0(const m2p *p, nt h)
{
    const int64_t c0 = p->c->w[0], cu = nt_dim(h, 1);
    nt w = P(p, 5, (int64_t[]){c0, cu, 1, 1, 1}, NT_M2_HE, (double)cu, "dec.0.p.w"), b = P(p, 1, (int64_t[]){c0}, NT_M2_ZERO, 0, "dec.0.p.b");
    return nt_add(nt_conv(h, w, nullptr, (int[]){0, 0, 0}, nullptr, 1), chan(b, 5));
}
/* MEGA2_SLAB=S: level 0's decoder (the upsample of level 1, the concat with the skip, both convs) and the head per z-slab of S
   planes, so no full-resolution working tensor of the step exists whole - its backward (at P512 the step's peak: the up part's
   data gradient, the convs' gradients, 33 + 17 + 17 B a voxel in fp8) a slab at a time. Each slab computes its halo itself
   (two planes of the first conv's input, one of the second's: (S + 4) / S and (S + 2) / S of their work), the upsample's from
   one coarse plane beyond (exact). The GroupNorms are slab-local (statistics over the planes each slab computes: a whole-window
   norm would be a barrier for every slab; ufsm's --l0-norm slab measured no loss from it) - a change of the network, so off by
   default. y and o's level-0 features are the slabs' outputs concatenated along z */
/* MEGA2_HEAD_STORE=fp8|mx4|bf16: each slab's head output (8 channels at full resolution, held from the forward to the loss's
   backward: at P512 slab 64 2.1 GB bf16 at the forward's peak) stored in the format, a scale per 32 consecutive voxels
   (nt_store_rows); the loss reads the rounded value. A precision mode, off by default */
static nt head_store(nt y)
{
    const char *e = getenv("MEGA2_HEAD_STORE");
    if (!e || !*e || !strcmp(e, "0")) return y;
    const int f = !strcmp(e, "fp8") ? NT_FMT_MX8 : !strcmp(e, "mx4") ? NT_FMT_MX4 : !strcmp(e, "bf16") ? NT_FMT_BF16 : -1;
    if (f < 0) fprintf(stderr, "MEGA2_HEAD_STORE=%s: fp8, mx4 or bf16\n", e), exit(1);
    return nt_store_rows(y, f, 0);
}
static nt dec0_slab(const m2p *p, nt h, nt sk0, const nt *sks, nt_mega2_out *o)   /* (sks: slab k's skip planes [za, zb), or null: sk0's) */
{
    const nt_mega2_cfg *c = p->c;
    if (c->addjoin) h = proj0(p, h);
    const int64_t D = nt_dim(sk0, 2), S = c->slab, nc = nt_dim(h, 2);
    const int64_t H0 = nt_dim(sk0, 3), W0 = nt_dim(sk0, 4), cu = nt_dim(h, 1), cs = nt_dim(sks ? sks[0] : sk0, 1);
    nt gu[2] = {0}, gs[2] = {0};
    if (c->prenorm)
        gu[0] = P(p, 1, (int64_t[]){cu}, NT_M2_ONE, 0, "dec.%d.nu.%c", 0, 'g'), gu[1] = P(p, 1, (int64_t[]){cu}, NT_M2_ZERO, 0, "dec.%d.nu.%c", 0, 'b'),
        gs[0] = P(p, 1, (int64_t[]){cs}, NT_M2_ONE, 0, "dec.%d.ns.%c", 0, 'g'), gs[1] = P(p, 1, (int64_t[]){cs}, NT_M2_ZERO, 0, "dec.%d.ns.%c", 0, 'b');
    const cbp q1 = cbs_par(p, c->addjoin ? cu : cu + cs, c->w[0], "dec", 0, 1), q2 = cbs_par(p, c->w[0], c->w[0], "dec", 0, 2);
    const int64_t c0 = c->w[0];
    nt hw = P(p, 5, (int64_t[]){c->out, c0, 1, 1, 1}, NT_M2_HE, (double)c0, "head.w"), hb = P(p, 1, (int64_t[]){c->out}, NT_M2_ZERO, 0, "head.b");
    nt ys[256], fs[256];
    int ns = 0;
    for (int64_t a = 0; a < D && ns < 256; a += S) {
        const int64_t b = a + S < D ? a + S : D, a1 = a ? a - 1 : 0, b1 = b < D ? b + 1 : D;
        const int64_t za = a1 ? a1 - 1 : 0, zb = b1 < D ? b1 + 1 : D;
        const int64_t ca = za / 2 - 1 > 0 ? za / 2 - 1 : 0, cb = (zb + 1) / 2 + 1 < nc ? (zb + 1) / 2 + 1 : nc;
        nt u = zsl(nt_upsample_linear(zsl(h, ca, cb), (int64_t[]){2 * (cb - ca), H0, W0}, 0), za - 2 * ca, zb - 2 * ca), sk = sks ? sks[ns] : zsl(sk0, za, zb);
        if (c->prenorm)
            u = nt_group_norm(u, cu < 8 ? (int)cu : 8, gu[0], gu[1], 1e-5), sk = nt_group_norm(sk, cs < 8 ? (int)cs : 8, gs[0], gs[1], 1e-5);
        nt x = c->addjoin ? zpad(nt_add(u, sk), a1 == 0, b1 == D)
                          : nt_concat(2, (nt[]){zpad(u, a1 == 0, b1 == D), zpad(sk, a1 == 0, b1 == D)}, 1);   /* (padded by part: stage_part stores the up part alone) */
        nt y1 = zpad(cbs_apply(p, &q1, x, 1, (int[]){0, 1, 1}), a == 0, b == D);
        fs[ns] = cbs_apply(p, &q2, y1, 1, (int[]){0, 1, 1});
        ys[ns] = head_store(nt_add(nt_conv(fs[ns], hw, nullptr, (int[]){0, 0, 0}, nullptr, 1), chan(hb, 5)));
        ns++;
    }
    if (o) o->lv[0] = o->f0 = nt_concat(ns, fs, 2);
    return nt_concat(ns, ys, 2);
}
/* MEGA2_SLAB (MEGA2_SLAB_ENC=0: not): level 0's encoder per z-slab too. Slab k computes the skip planes dec0_slab's slab k reads,
   [za, zb) (its planes [a, b) and two beyond each side: (S + 4) / S of the convs' work, the first conv one plane more each side), so
   each decoder slab's skip is one stored tensor and no whole full-resolution skip exists; the GroupNorms slab-local (over the
   planes each slab computes). Level 1's down conv per slab too, from that slab's planes [a - 1, b) (S even), its outputs
   [a / 2, b / 2) concatenated and normalised whole (level 1 is an eighth). sks gets the skips; returns level 1's input */
static nt enc0_slab(const m2p *p, nt x, nt *sks, int *nsk)
{
    const nt_mega2_cfg *c = p->c;
    const int64_t D = nt_dim(x, 2), S = c->slab;
    const cbp q1 = cbs_par(p, nt_dim(x, 1), c->w[0], "enc", 0, 1), q2 = cbs_par(p, c->w[0], c->w[0], "enc", 0, 2);
    const cbp qd = cbs_par(p, c->w[0], c->w[1], "down", 1, 0);
    nt ds[256];
    int ns = 0;
    for (int64_t a = 0; a < D && ns < 256; a += S) {
        const int64_t b = a + S < D ? a + S : D, a1 = a ? a - 1 : 0, b1 = b < D ? b + 1 : D;
        const int64_t za = a1 ? a1 - 1 : 0, zb = b1 < D ? b1 + 1 : D;   /* (dec0_slab's skip planes) */
        const int64_t ya = za ? za - 1 : 0, yb = zb < D ? zb + 1 : D, xa = ya ? ya - 1 : 0, xb = yb < D ? yb + 1 : D;
        nt y1 = zpad(cbs_apply(p, &q1, zpad(zsl(x, xa, xb), ya == 0, yb == D), 1, (int[]){0, 1, 1}), za == 0, zb == D);
        nt e = sks[ns] = cbs_apply(p, &q2, y1, 1, (int[]){0, 1, 1});
        ds[ns++] = nt_act_store(nt_conv(zpad(zsl(e, a ? a - 1 - za : 0, b - za), a == 0, 0), cbs_w(p, &qd), (int[]){2, 2, 2}, (int[]){0, 1, 1}, nullptr, 1));   /* (stored as a whole conv's output is) */
    }
    *nsk = ns;
    return cbs_post(p, &qd, nt_concat(ns, ds, 2));
}
static const float *grid(int64_t D, int64_t H, int64_t W)   /* (kept per grid: a few sizes in a process) */
{
    static struct { int64_t d, h, w; float *p; } c[8];
    static int n;
    for (int i = 0; i < n; i++)
        if (c[i].d == D && c[i].h == H && c[i].w == W) return c[i].p;
    float *p = malloc(sizeof(float) * 3 * (size_t)(D * H * W));
    nt_grid_pos(p, 0, (int)D, (int)H, (int)W);
    if (n < 8) c[n].d = D, c[n].h = H, c[n].w = W, c[n++].p = p;
    return p;
}
nt nt_mega2_forward(const nt_mega2_cfg *c, nt x, nt_mega2_out *o, nt_mega2_par par, void *ctx)
{
    const m2p p = {par, ctx, c};
    const int L = c->levels;
    nt skip[8], h = x, h1 = {0}, sks[256];
    int nsk = 0;
    for (int l = 0; l < L; l++) {
        if (l == 1 && nsk) h = h1;   /* (enc0_slab's) */
        else if (l) h = cbs(&p, h, c->w[l], 2, "down", l, 0);
        if (l == 1) h1 = h;
        if (!l && c->slab > 0 && c->slabenc && nt_dim(x, 2) > c->slab && L > 1 && c->slab % 2 == 0) {
            h1 = enc0_slab(&p, h, sks, &nsk);
            skip[l] = h;   /* (only its shape: dec0_slab reads sks) */
            continue;
        }
        h = cbs(&p, h, c->w[l], 1, "enc", l, 1);
        h = cbs(&p, h, c->w[l], 1, "enc", l, 2);
        skip[l] = h;
    }
    const int64_t N = nt_dim(h, 0), C = nt_dim(h, 1), D = nt_dim(h, 2), H = nt_dim(h, 3), W = nt_dim(h, 4), F = c->mlp;
    nt t = nt_transpose(nt_reshape(h, 3, (int64_t[]){N, C, -1}), 1, 2);
    for (int b = 0; b < c->blocks; b++) {
        const char *f = "bott.%d.%s";
        nt_attn_block_p a = {c->heads, grid(D, H, W), c->rope_base,
                             P(&p, 1, (int64_t[]){C}, NT_M2_ONE, 0, f, b, "ln1g"), P(&p, 1, (int64_t[]){C}, NT_M2_ZERO, 0, f, b, "ln1b"),
                             P(&p, 2, (int64_t[]){C, 3 * C}, NT_M2_NORMAL, 0.05, f, b, "wqkv"), P(&p, 1, (int64_t[]){3 * C}, NT_M2_ZERO, 0, f, b, "bqkv"),
                             P(&p, 1, (int64_t[]){C}, NT_M2_ONE, 0, f, b, "qg"), P(&p, 1, (int64_t[]){C}, NT_M2_ONE, 0, f, b, "kg"),
                             P(&p, 2, (int64_t[]){C, C}, NT_M2_ZERO, 0, f, b, "wo"), P(&p, 1, (int64_t[]){C}, NT_M2_ZERO, 0, f, b, "bo"),
                             P(&p, 1, (int64_t[]){C}, NT_M2_ONE, 0, f, b, "ln2g"), P(&p, 1, (int64_t[]){C}, NT_M2_ZERO, 0, f, b, "ln2b"),
                             P(&p, 2, (int64_t[]){C, 2 * F}, NT_M2_NORMAL, 0.05, f, b, "w1"), P(&p, 1, (int64_t[]){2 * F}, NT_M2_ZERO, 0, f, b, "b1"),
                             P(&p, 2, (int64_t[]){F, C}, NT_M2_ZERO, 0, f, b, "w2"), P(&p, 1, (int64_t[]){C}, NT_M2_ZERO, 0, f, b, "b2")};
        t = nt_attn_block(t, &a);
    }
    if (o) memset(o, 0, sizeof *o), o->tok = t, o->down1 = h1;
    h = nt_reshape(nt_transpose(t, 1, 2), 5, (int64_t[]){N, C, D, H, W});
    if (o) o->lv[L - 1] = h;
    const int sl = c->slab > 0 && nt_dim(skip[0], 2) > c->slab;
    for (int l = L - 2; l >= sl; l--) {
        int64_t sz[3];
        for (int d = 0; d < 3; d++) sz[d] = nt_dim(skip[l], 2 + d);
        const int aj = c->addjoin && l == 0;
        nt u = nt_upsample_linear(aj ? proj0(&p, h) : h, sz, 0), sk = skip[l];
        if (c->prenorm) u = gn(&p, u, "dec.%d.nu.%c", l), sk = gn(&p, sk, "dec.%d.ns.%c", l);
        h = aj ? nt_add(u, sk) : nt_concat(2, (nt[]){u, sk}, 1);
        h = cbs(&p, h, c->w[l], 1, "dec", l, 1);
        h = cbs(&p, h, c->w[l], 1, "dec", l, 2);
        if (o) o->lv[l] = h;
    }
    if (sl) {
        nt y = dec0_slab(&p, h, skip[0], nsk ? sks : nullptr, o);
        if (o) o->heads = y;
        return y;
    }
    if (o) o->f0 = h;
    const int64_t c0 = nt_dim(h, 1);
    nt hw = P(&p, 5, (int64_t[]){c->out, c0, 1, 1, 1}, NT_M2_HE, (double)c0, "head.w"), hb = P(&p, 1, (int64_t[]){c->out}, NT_M2_ZERO, 0, "head.b");
    nt y = nt_add(nt_conv(h, hw, nullptr, (int[]){0, 0, 0}, nullptr, 1), chan(hb, 5));
    if (o) o->heads = y;
    return y;
}
