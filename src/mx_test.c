/* Stored formats (NWC_ACT): the codecs of mxq.inc against the plain rounding of ref.c, and a two-conv net with its gradients
   through each format, compiled on the CPU and the GPU (direct convs and GEMMs) against the reference, which emulates the same
   quantisation. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <dirent.h>
#include <cuda_runtime.h>
#include "jit.h"
#include "../third_party/ultra/mx.h"

#define F static inline
static inline uint32_t nwc_bits(float f) { return f2u(f); }
static inline float nwc_float(uint32_t u) { return u2f(u); }
static inline unsigned nwc_e2m1(float x) { return e2m1_rn(x); }
static inline float nwc_e2m1_dec(unsigned n) { return e2m1_dec(n); }
static inline float nwc_bf16(float v) { return (float)nwc_quant(v, NT_FMT_BF16); }
#include "mxq.inc"
#undef F

static int test_mx_codec(void)
{
    int bad = 0;
    for (unsigned c = 0; c < 256; c++)   /* every code but NaN decodes and encodes back */
        if ((c & 0x7f) != 0x7f && nwc_enc_e4m3(nwc_dec_e4m3(c)) != (c == 0x80 ? 0x80u : c)) bad++, printf("  e4m3 code %02x\n", c);
    /* enc(q(y)) = enc(dec(enc(y))) = enc(y): the kernels' fp8 stores without stochastic rounding encode y itself (conv_cu.c, emit.c).
       Every float whose low 11 mantissa bits are 0, 1, 0x3ff, 0x400, 0x401 or 0x7ff (the ties and their neighbours: e4m3 keeps at
       most 3 of the 23 bits); NWC_ENCCHK_ALL=1: all 2^32 (15 s; none differ, 2026-12-10; e2m1 too, 42 s, 2026-12-20) */
    const int all = getenv("NWC_ENCCHK_ALL") != 0;
    static const uint32_t lo[6] = {0, 1, 0x3ff, 0x400, 0x401, 0x7ff};
    for (uint64_t hi = 0; hi < (all ? 1ull << 32 : 1ull << 21); hi++)
        for (int l = 0; l < (all ? 1 : 6); l++) {
            const uint32_t u = all ? (uint32_t)hi : (uint32_t)(hi << 11 | lo[l]);
            const unsigned e = nwc_enc_e4m3(nwc_float(u));
            if (nwc_enc_e4m3(nwc_q_e4m3(nwc_float(u), 0, 0)) != e && bad++ < 4) printf("  enc(q(%08x)) != enc\n", u);
            /* (e2m1 the same: the mx4 stores encode y itself too, emit.c / conv_cu.c nwc_q4_requant) */
            if (nwc_e2m1(nwc_q_e2m1(nwc_float(u), 0, 0)) != nwc_e2m1(nwc_float(u)) && bad++ < 8) printf("  e2m1 enc(q(%08x)) != enc\n", u);
        }
    for (unsigned c = 0; c < 16; c++)   /* every e2m1 code decodes and encodes back (-0 too) */
        if (nwc_e2m1(e2m1_dec(c)) != c) bad++, printf("  e2m1 code %x\n", c);
    uint64_t h = 1;
    for (int i = 0; i < 200000; i++) {   /* round to nearest = ref.c's e4m3 / e2m1 */
        h = nwc_hash(h, (uint64_t)i);
        const float y = (float)((double)(h >> 11) * 0x1p-53 * 960 - 480) * (i & 1 ? 1.f : 0x1p-7f);
        if (nwc_q_e4m3(y, 0, 0) != (float)nwc_quant(y, NT_FMT_E4M3)) bad++;
        const float z = y * 0x1p-6f;
        if (nwc_q_e2m1(z, 0, 0) != e2m1_dec(e2m1_rn(z))) bad++;
    }
    /* stochastic rounding: on the grid, a neighbour of y, and unbiased (the mean within 4 sigma of a step) */
    const float y8[4] = {0.3f, 2.7f, 113.f, 0.0041f}, y4[4] = {0.3f, 1.3f, 2.7f, 5.1f}, s8[4] = {0x1p-5f, 0x1p-2f, 8, 0x1p-9f}, s4[4] = {.5f, .5f, 1, 2};
    for (int t = 0; t < 4; t++) {
        double m8 = 0, m4 = 0;
        const int n = 1 << 16;
        for (int i = 0; i < n; i++) {
            const float u = nwc_sr_u(7, (uint64_t)i), a = nwc_q_e4m3(y8[t], u, 1), b = nwc_q_e2m1(y4[t], u, 1);
            if (fabsf(a - y8[t]) >= s8[t] || fabsf(b - y4[t]) >= s4[t] || nwc_q_e4m3(a, 0, 0) != a || nwc_q_e2m1(b, 0, 0) != b) bad++;
            m8 += a, m4 += b;
        }
        if (fabs(m8 / n - y8[t]) > 2 * s8[t] / 256 || fabs(m4 / n - y4[t]) > 2 * s4[t] / 256)
            bad++, printf("  sr mean %g %g: %g %g\n", y8[t], y4[t], m8 / n, m4 / n);
    }
    return bad;
}
NWC_TEST_F(mx_codec, NWC_T_QUICK);

/* the stochastic rounding's uniforms (nwc_sr_uc: four neighbours of a block share a hash, 16 bits each):
   - the bound: of the 65536 values a uniform takes, those below a fraction r are r 65536 to within a half, so P(up) is r to
     2^-17 of a step, and a value on the grid never moves;
   - the values rounded are unbiased, to 5 sigma of n draws, at fractions near 0 and 1 too;
   - no pattern: a uniform is uncorrelated (5 sigma) with its neighbours along the channels (the shared hash's and the next
     one's), along each axis of the volume, and with the same element's under another seed; each channel's mean is a half */
static int test_mx_sr_uniform(void)
{
    int bad = 0;
    for (int t = 0; t <= 4096; t++) {
        const float r = t & 1 ? (float)t * 0x1p-12f : (float)t * 0x1p-12f + 0x1.8p-18f;
        if (r >= 1) continue;
        int n = 0;
        for (int k = 0; k < 65536; k++) n += ((float)k + 0.5f) * 0x1p-16f < r;
        if (fabs(n * 0x1p-16 - r) > 0x1p-17 && bad++ < 4) printf("  P(up) %g for %g\n", n * 0x1p-16, r);
    }
    enum { X = 32, P = X * X * X, C = 32 };
    float *u = malloc(sizeof *u * P * C), *w = malloc(sizeof *w * P * C);
    for (int p = 0; p < P; p++)
        for (int c = 0; c < C; c++) {
            u[p * C + c] = nwc_sr_uc(0x51ab5eed1ull, (uint64_t)p, (uint64_t)c, P), w[p * C + c] = nwc_sr_uc(0x51ab5eed3ull, (uint64_t)p, (uint64_t)c, P);
            if (!(u[p * C + c] > 0 && u[p * C + c] < 1)) bad++;
        }
    for (int c = 0; c < C; c++) {
        double m = 0;
        for (int p = 0; p < P; p++) m += u[p * C + c];
        if (fabs(m / P - 0.5) > 5 * 0.288675 / sqrt(P)) bad++, printf("  channel %d: mean %g\n", c, m / P);
    }
    static const int lag[][2] = {{1, 0}, {2, 0}, {3, 0}, {4, 0}, {8, 0}, {16, 0}, {0, 1}, {0, 2}, {0, 4}, {0, X}, {0, X * X}, {1, 1}, {3, X}};
    for (int l = 0; l <= (int)(sizeof lag / sizeof *lag); l++) {   /* (the last: the other seed) */
        const int dc = l < (int)(sizeof lag / sizeof *lag) ? lag[l][0] : 0, dp = l < (int)(sizeof lag / sizeof *lag) ? lag[l][1] : 0;
        const float *v = l < (int)(sizeof lag / sizeof *lag) ? u : w;
        double s = 0;
        int64_t n = 0;
        for (int p = 0; p + dp < P; p++)
            for (int c = 0; c + dc < C; c++) s += (u[p * C + c] - 0.5) * (v[(p + dp) * C + c + dc] - 0.5), n++;
        const double r = s / (double)n * 12;
        if (fabs(r) > 5 / sqrt((double)n)) bad++, printf("  lag %d channels, %d positions%s: correlation %g\n", dc, dp, v == w ? ", another seed" : "", r);
    }
    static const float fr[6] = {0.002f, 0.03f, 0.25f, 0.5f, 0.77f, 0.998f};
    for (int t = 0; t < 6; t++)
        for (int f4 = 0; f4 < 2; f4++) {   /* 2 .. 3 (e2m1: a step of 1), 1 .. 1.125 (e4m3) */
            const float y = f4 ? 2 + fr[t] : 1 + fr[t] * 0.125f, st = f4 ? 1 : 0.125f, lo = f4 ? 2 : 1;
            double m = 0;
            for (int i = 0; i < P * C; i++) {
                const float q = f4 ? nwc_q_e2m1(i & 1 ? -y : y, u[i], 1) : nwc_q_e4m3(i & 1 ? -y : y, u[i], 1);
                if (fabsf(q) != lo && fabsf(q) != lo + st) bad++;
                m += fabsf(q);
            }
            const double e = (m / (P * C) - y) / st, sg = sqrt(fr[t] * (1 - fr[t]) / (P * C));
            if (fabs(e) > 5 * sg + 0x1p-17) bad++, printf("  %s at %g of a step: bias %g of a step (sigma %g)\n", f4 ? "e2m1" : "e4m3", fr[t], e, sg);
        }
    for (int i = 0; i < 65536; i++)
        if (nwc_q_e2m1(3.f, u[i], 1) != 3.f || nwc_q_e4m3(1.125f, u[i], 1) != 1.125f || nwc_q_e2m1(0.f, u[i], 1) != 0.f) bad++;
    free(u), free(w);
    return bad;
}
NWC_TEST_F(mx_sr_uniform, NWC_T_QUICK);

static int have_gpu(void)
{
    int n = 0;
    return !cudaGetDeviceCount(&n) && n > 0;
}

/* conv(relu(conv(X, W1)), W2) against R (gn: silu(group norm) in place of the relu, so NWC_ACT is placed at the producers:
   conv 1's epilogue stores its output, conv 2 stages the norm, conv 2's data gradient is stored by its epilogue), its value
   and gradients: y, dW1, dW2, dX into o; bias_net: relu(conv 1 + b) with a parameter b, its gradient (a channel sum of the
   gradient conv 2's data-gradient epilogue stores, lower.c dg_epi) after dX */
static int gn_net, st_net, bias_net;   /* (st_net: conv 1 of stride 2, its data gradient the parity phases) */
static void net(int backend, int N, int Ci, int C1, int C2, int D, float *const *in, float *o)
{
    const int s = st_net ? 2 : 1;
    const int64_t xs[5] = {N, Ci, s * D, s * (D + 1), s * (D + 2)}, w1s[5] = {C1, Ci, 3, 3, 3}, w2s[5] = {C2, C1, 3, 3, 3}, ys[5] = {N, C2, D, D + 1, D + 2};
    nwc_set_backend(backend);
    nt W1 = nt_param("w1", 5, w1s), W2 = nt_param("w2", 5, w2s);
    nt_param_set(W1, in[1]), nt_param_set(W2, in[2]);
    nt_step_begin();
    nt B = nt_param("b1", 5, (int64_t[]){1, C1, 1, 1, 1});
    {
        float bv[256];
        for (int c = 0; c < C1 && c < 256; c++) bv[c] = 0.1f * (float)(c % 5) - 0.15f;
        nt_param_set(B, bv);
    }
    nt X = nt_input(NT_F32, 5, xs, in[0]), R = nt_input(NT_F32, 5, ys, in[3]);
    nt h = nt_conv(X, W1, (int[]){s, s, s}, (int[]){1, 1, 1}, nullptr, 1);
    h = gn_net ? nt_silu(nt_group_norm(h, gn_net, nullptr, nullptr, 1e-5))
        : bias_net ? nt_relu(nt_add(h, nt_expand(B, 5, (int64_t[]){N, C1, D, D + 1, D + 2}))) : nt_relu(nt_adds(h, 0.1));
    nt y = nt_conv(h, W2, nullptr, (int[]){1, 1, 1}, nullptr, 1), g[4];
    nt_grad(nt_sum_all(nt_mul(y, R)), 3 + bias_net, (nt[]){W1, W2, X, B}, g);
    const int64_t ny = nt_numel(y), n1 = nt_numel(W1), n2 = nt_numel(W2), nx = nt_numel(X);
    nt_out(y, o), nt_out(g[0], o + ny), nt_out(g[1], o + ny + n1), nt_out(g[2], o + ny + n1 + n2);
    if (bias_net) nt_out(nt_muls(g[3], 2.0), o + ny + n1 + n2 + nx);   /* (not a root itself: find_qsums) */
    nt_step_end();
    nt_free_all();
}

static int act_case(const char *fmt, int sr, int N, int Ci, int C1, int C2, int D, double qtol, int gn)
{
    gn_net = gn;
    const int64_t V = (int64_t)D * (D + 1) * (D + 2), VX = st_net ? 8 * V : V, len[5] = {N * C2 * V, C1 * Ci * 27, C2 * C1 * 27, N * Ci * VX, bias_net ? C1 : 0};
    const int64_t nin[4] = {N * Ci * VX, C1 * Ci * 27, C2 * C1 * 27, N * C2 * V}, tot = len[0] + len[1] + len[2] + len[3] + len[4];
    float *in[4], *ref = malloc(sizeof(float) * (size_t)tot), *o = malloc(sizeof(float) * (size_t)tot);
    uint64_t h = 99;
    for (int t = 0; t < 4; t++) {
        in[t] = malloc(sizeof(float) * (size_t)nin[t]);
        const double sc = t == 0 ? 2 : t == 3 ? 1e-3 : 1 / sqrt(27.0 * (t == 1 ? Ci : C1));   /* a small gradient: scaled blocks matter */
        for (int64_t i = 0; i < nin[t]; i++) h = nwc_hash(h, (uint64_t)i), in[t][i] = (float)(((double)(h >> 11) * 0x1p-53 - 0.5) * sc);
        /* weights k / 8 2^s, |k| <= 8: exact in bf16 and in e4m3 under any block scale, so neither the bf16 mma nor the fp8
           path's block-scaled one (which rounds the weights to e4m3 per 32 input channels) rounds them; nor the stored formats */
        if (t == 1 || t == 2) {
            const double s2 = exp2(floor(log2(sc * 2)));
            for (int64_t i = 0; i < nin[t]; i++) in[t][i] = (float)(nearbyint(in[t][i] / s2 * 16) / 8 * s2);
            /* mx4: e2m1 grid values 2^s (the e2m1 mma rounds the weights to e2m1 per 32 input channels; a block whose largest
               value is smaller scales by a smaller power of two, the grid times 2 for values up to 3 is on the grid) */
            if (!strcmp(fmt, "mx4"))
                for (int64_t i = 0; i < nin[t]; i++) in[t][i] = nwc_e2m1_dec(nwc_e2m1((float)(in[t][i] / s2 * 6))) * (float)(s2 / 4);
        }
    }
    const int pf = fmt[0] == 'p';   /* p<pattern>: NWC_PREC_FORCE, the sites' formats mixed */
    const char *ev = pf ? "NWC_PREC_FORCE" : "NWC_ACT", *fv = fmt + pf;
    setenv(ev, fv, 1);
    if (sr) setenv("NWC_ACT_SR", "1", 1);
    net(BK_REF, N, Ci, C1, C2, D, in, ref);
    int bad = 0;
    {   /* the format's own error: the reference with it against the reference in f32 */
        unsetenv(ev);
        net(BK_REF, N, Ci, C1, C2, D, in, o);
        setenv(ev, fv, 1);
        double mx = 0, err = 0;
        for (int64_t i = 0; i < len[0]; i++) mx = fmax(mx, fabs(o[i])), err = fmax(err, fabs((double)ref[i] - o[i]));
        const int ok = err > 0 && err <= qtol * mx;
        printf("  %s%s%s%s%s %d->%d->%d: y against f32 %.1e%s\n", fmt, sr ? "+sr" : "", gn ? " gn" : "", st_net ? " s2" : "", bias_net ? " b" : "", Ci, C1, C2, err / mx, ok ? "" : " FAIL");
        bad |= !ok;
    }
    static const char *const cfg[][2] = {{"cpu", nullptr}, {"bf16", nullptr}, {"f32", nullptr}, {"bf16", "1"}};
    /* the reference emulates the quantisation: only an element on a rounding boundary could differ; with the norm in the
       staging the bf16 mma rounds its operand (2^-9); so does Ada's e4m3 mma (no block scale: its sums, of a truncated
       accumulator, scaled after it), which moves elements across the next format's rounding boundaries */
    const int ada = have_gpu() && strcmp(fmt, "bf16") && nwc_gpu_has(GPU_F8MMA) && !nwc_gpu_has(GPU_MXMMA);
    for (int c = 0; c < 4; c++) {
        /* (an f32 site before a stored one: the bf16 mma rounds it, the store after may round an element the other way, an
           fp8 / e2m1 step; the CPU and f32 GEMM runs check the mixed formats exactly) */
        const double tol = c == 0 || c == 2 ? 1e-5 : pf ? 5e-2 : gn || (ada && c == 1) ? 1e-2 : 1e-5;
        if (c && !have_gpu()) break;
        if (c) setenv("NWC_GEMM", cfg[c][0], 1);
        if (cfg[c][1]) setenv("NWC_NO_DCONV", "1", 1);
        net(c ? BK_GPU : BK_CPU, N, Ci, C1, C2, D, in, o);
        unsetenv("NWC_GEMM"), unsetenv("NWC_NO_DCONV");
        printf("  %s%s%s%s%s %d->%d->%d %-9s", fmt, sr ? "+sr" : "", gn ? " gn" : "", st_net ? " s2" : "", bias_net ? " b" : "", Ci, C1, C2, c == 3 ? "bf16 gemm" : cfg[c][0]);
        int64_t off = 0;
        static const char *const what[5] = {"y", "dw1", "dw2", "dx", "db"};
        for (int t = 0; t < 4 + bias_net; t++) {
            double mx = 0, err = 0;
            for (int64_t i = 0; i < len[t]; i++) {
                mx = fmax(mx, fabs(ref[off + i]));
                const double e = fabs((double)ref[off + i] - o[off + i]);
                err = e > err || e != e ? e : err;
            }
            const int ok = err <= tol * mx;
            printf(" %s %.1e%s", what[t], err / mx, ok ? "" : " FAIL");
            bad |= !ok;
            off += len[t];
        }
        printf("\n");
    }
    unsetenv("NWC_ACT"), unsetenv("NWC_ACT_SR"), unsetenv("NWC_PREC_FORCE");
    nwc_set_backend(BK_CPU);
    for (int t = 0; t < 4; t++) free(in[t]);
    free(ref), free(o);
    fflush(stdout);
    return bad;
}

/* stochastic rounding keyed by the step (nwc.h nwc_sr_set): a program's second run rounds with other uniforms than its first,
   the reference's second run of the graph the same ones (the GPU against it at each run); NWC_SR_STEP=0 the same every run */
static int sr_step_case(void)
{
    if (!have_gpu()) return printf("  sr step: no GPU run time\n"), 0;
    enum { N = 2, Ci = 8, C1 = 40, C2 = 16, D = 5 };
    const int64_t V = (int64_t)D * (D + 1) * (D + 2), nin[4] = {N * Ci * V, C1 * Ci * 27, C2 * C1 * 27, N * C2 * V};
    const int64_t tot = nin[3] + nin[1] + nin[2] + nin[0];
    float *in[4], *o[2][3];
    uint64_t h = 7;
    for (int t = 0; t < 4; t++) {
        in[t] = malloc(sizeof(float) * (size_t)nin[t]);
        const double sc = t == 0 ? 2 : t == 3 ? 1e-3 : 1 / sqrt(27.0 * (t == 1 ? Ci : C1));
        for (int64_t i = 0; i < nin[t]; i++) h = nwc_hash(h, (uint64_t)i), in[t][i] = (float)(((double)(h >> 11) * 0x1p-53 - 0.5) * sc);
        if (t == 1 || t == 2) {   /* (exact in e4m3 under any block scale, as act_case) */
            const double s2 = exp2(floor(log2(sc * 2)));
            for (int64_t i = 0; i < nin[t]; i++) in[t][i] = (float)(nearbyint(in[t][i] / s2 * 16) / 8 * s2);
        }
    }
    setenv("NWC_ACT", "fp8", 1), setenv("NWC_ACT_SR", "1", 1);
    int bad = 0;
    for (int off = 0; off < 2; off++) {
        if (off) setenv("NWC_SR_STEP", "0", 1);
        nwc_jit_reset();
        for (int run = 0; run < 2; run++)
            for (int c = 0; c < 3; c++) o[run][c] = malloc(sizeof(float) * (size_t)tot);
        for (int bk = 0; bk < 2; bk++) {   /* (two steps of one graph: nt_free_all after both, net's would drop the program) */
            if (bk) setenv("NWC_GEMM", "bf16", 1);
            nwc_set_backend(bk ? BK_GPU : BK_REF);
            const int64_t xs[5] = {N, Ci, D, D + 1, D + 2}, w1s[5] = {C1, Ci, 3, 3, 3}, w2s[5] = {C2, C1, 3, 3, 3}, ys[5] = {N, C2, D, D + 1, D + 2};
            nt W1 = nt_param("w1", 5, w1s), W2 = nt_param("w2", 5, w2s);
            nt_param_set(W1, in[1]), nt_param_set(W2, in[2]);
            for (int run = 0; run < 2; run++) {
                nt_step_begin();
                nt X = nt_input(NT_F32, 5, xs, in[0]), R = nt_input(NT_F32, 5, ys, in[3]);
                nt hh = nt_relu(nt_adds(nt_conv(X, W1, nullptr, (int[]){1, 1, 1}, nullptr, 1), 0.1));
                nt y = nt_conv(hh, W2, nullptr, (int[]){1, 1, 1}, nullptr, 1), g[3];
                nt_grad(nt_sum_all(nt_mul(y, R)), 3, (nt[]){W1, W2, X}, g);
                const int64_t ny = nt_numel(y), n1 = nt_numel(W1), n2 = nt_numel(W2);
                float *d = o[run][bk];
                nt_out(y, d), nt_out(g[0], d + ny), nt_out(g[1], d + ny + n1), nt_out(g[2], d + ny + n1 + n2);
                nt_step_end();
            }
            nt_free_all();
            unsetenv("NWC_GEMM");
        }
        double dr = 0, mx = 0, e[2] = {0, 0};
        for (int64_t i = 0; i < tot; i++) {
            mx = fmax(mx, fabs(o[0][0][i])), dr = fmax(dr, fabs((double)o[1][0][i] - o[0][0][i]));
            for (int run = 0; run < 2; run++) e[run] = fmax(e[run], fabs((double)o[run][1][i] - o[run][0][i]));
        }
        const double tol = nwc_gpu_has(GPU_F8MMA) && !nwc_gpu_has(GPU_MXMMA) ? 1e-4 : 1e-5;   /* (Ada's e4m3 mma rounds its sums, act_case: 2.3e-5 on an RTX 4070 Ti Super; two runs' uniforms differ by 4.5e-4) */
        const int ok = e[0] <= tol * mx && e[1] <= tol * mx && (off ? dr == 0 : dr > 0);
        printf("  sr step%s: the reference's runs differ by %.1e, the GPU against it %.1e %.1e %s\n", off ? " (NWC_SR_STEP=0)" : "", dr / mx, e[0] / mx,
               e[1] / mx, ok ? "ok" : "FAIL");
        bad |= !ok;
        for (int run = 0; run < 2; run++)
            for (int c = 0; c < 3; c++) free(o[run][c]);
    }
    unsetenv("NWC_ACT"), unsetenv("NWC_ACT_SR"), unsetenv("NWC_SR_STEP");
    nwc_jit_reset();
    nwc_set_backend(BK_CPU);
    for (int t = 0; t < 4; t++) free(in[t]);
    return bad;
}
static int test_sr_step(void) { return sr_step_case(); }
NWC_TEST_F(sr_step, NWC_T_QUICK | NWC_T_PLAIN);
/* NWC_STORE_BF16 (lower.c store_reader): a training step's temporaries stored bf16 where every reader decodes them (maps, the
   convs' operands, a GEMM, through views): against the same step in f32, within bf16's rounding */
extern int nwc_store_bf16_last;
static int test_store_bf16(void)
{
    if (!have_gpu()) return printf("  store bf16: no GPU run time\n"), 0;
    enum { N = 2, Ci = 8, C1 = 16, C2 = 16, D = 6 };
    const int64_t V = (int64_t)D * D * D, nin[4] = {N * Ci * V, C1 * Ci * 27, C2 * C1 * 27, N * C2 * V}, ws[2] = {C2, C2};
    const int64_t tot = nin[3] + nin[1] + nin[2] + nin[0] + C2 * C2;
    float *in[5], *o[2];
    uint64_t h = 11;
    for (int t = 0; t < 5; t++) {
        const int64_t m = t < 4 ? nin[t] : C2 * C2;
        in[t] = malloc(sizeof(float) * (size_t)m);
        const double sc = t == 0 ? 2 : t == 3 ? 1e-3 : t == 4 ? 0.25 : 1 / sqrt(27.0 * (t == 1 ? Ci : C1));
        for (int64_t i = 0; i < m; i++) h = nwc_hash(h, (uint64_t)i), in[t][i] = (float)(((double)(h >> 11) * 0x1p-53 - 0.5) * sc);
    }
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_DCONV_ANY", "1", 1);   /* (the direct convs: an output its epilogue stores bf16) */
    int bad = 0, nst = 0;
    for (int on = 0; on < 2; on++) {
        if (on) setenv("NWC_STORE_BF16", "0.000001", 1);
        nwc_set_backend(BK_GPU);
        o[on] = malloc(sizeof(float) * (size_t)tot);
        const int64_t xs[5] = {N, Ci, D, D, D}, w1s[5] = {C1, Ci, 3, 3, 3}, w2s[5] = {C2, C1, 3, 3, 3}, ys[5] = {N, C2, D, D, D};
        nt W1 = nt_param("w1", 5, w1s), W2 = nt_param("w2", 5, w2s), M = nt_param("m", 2, ws);
        nt_param_set(W1, in[1]), nt_param_set(W2, in[2]), nt_param_set(M, in[4]);
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, xs, in[0]), R = nt_input(NT_F32, 5, ys, in[3]);
        nt c1 = nt_conv(X, W1, nullptr, (int[]){1, 1, 1}, nullptr, 1);
        nt hh = nt_relu(nt_add(nt_mul(c1, c1), nt_adds(c1, 0.1)));   /* (elementwise temporaries, a conv's operand) */
        nt y = nt_add(nt_conv(hh, W2, nullptr, (int[]){1, 1, 1}, nullptr, 1), hh);   /* (a residual: maps the convs' epilogues compute, forward and data gradient) */
        nt yt = nt_reshape(nt_permute(nt_mul(y, nt_adds(y, 1.0)), (int[]){0, 2, 3, 4, 1}), 2, (int64_t[]){N * V, C2});   /* (a GEMM's operand through views) */
        nt z = nt_matmul(yt, M), g[4];
        nt_grad(nt_add(nt_sum_all(nt_mul(y, R)), nt_sum_all(nt_mul(z, z))), 4, (nt[]){W1, W2, X, M}, g);
        const int64_t ny = nt_numel(y), n1 = nt_numel(W1), n2 = nt_numel(W2), nx = nt_numel(X);
        nt_out(nt_muls(y, 1.0), o[on]), nt_out(g[0], o[on] + ny), nt_out(g[1], o[on] + ny + n1), nt_out(g[2], o[on] + ny + n1 + n2), nt_out(g[3], o[on] + ny + n1 + n2 + nx);
        nt_step_end();
        if (on) nst = nwc_store_bf16_last;
        nt_free_all();
        unsetenv("NWC_STORE_BF16");
    }
    unsetenv("NWC_GEMM"), unsetenv("NWC_DCONV_ANY");
    nwc_set_backend(BK_CPU);
    double mx = 0, e = 0;
    for (int64_t i = 0; i < tot; i++) mx = fmax(mx, fabs(o[0][i])), e = fmax(e, fabs((double)o[1][i] - o[0][i]));
    const int ok = nst >= 7 && e <= 3e-2 * mx;   /* (the residual's map its conv's epilogue computes among them) */
    printf("  store bf16: %d temporaries stored bf16, max error / scale %.1e %s\n", nst, e / mx, ok ? "ok" : "FAIL");
    bad |= !ok;
    for (int t = 0; t < 5; t++) free(in[t]);
    free(o[0]), free(o[1]);
    return bad;
}
NWC_TEST_F(store_bf16, NWC_T_QUICK | NWC_T_PLAIN);   /* (it sets NWC_GEMM itself) */
/* NWC_STORE_BF16 leaves a field of 1 to 3 channels f32 (lower.c store_skip): a loss on the differences of a large value's neighbours
   (a phase in cycles, as WSM's) has f32's gradient; NWC_STORE_BF16_FEW=1, as it was: bf16's noise in the differences shows */
static int test_store_bf16_few(void)
{
    if (!have_gpu()) return printf("  no GPU run time\n"), NWC_SKIP;
    enum { C = 8, S = 16, N = S * S * S };
    float *x = malloc(sizeof *x * C * N), *f = malloc(sizeof *f * N);
    uint64_t h = 19;
    int bad = 0;
    for (int i = 0; i < C * N; i++) h = nwc_hash(h, (uint64_t)i), x[i] = (float)((double)(h >> 11) * 0x1p-52 - 1) * 0.02f;
    for (int i = 0; i < N; i++) f[i] = (float)(i % S) * 0.001f;
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_PREC", "f32", 1);
    nwc_set_backend(BK_GPU);
    for (int flat = 0; flat < 2; flat++) {   /* (flat: brought to [S][S][S], a label taken off it there, as a loss does) */
        float g[3][C], l[3];
        int st[3];
        for (int a = 0; a < 3; a++) {
            if (a) setenv("NWC_STORE_BF16", "0.000001", 1);
            if (a == 2) setenv("NWC_STORE_BF16_FEW", "1", 1);
            nwc_jit_reset();
            nt w = nt_param("sbf.w", 5, (int64_t[]){1, C, 1, 1, 1}), gw;
            nt_param_set(w, (float[C]){1, -1, .5f, .25f, -.5f, 1, .75f, -.25f});
            nt_step_begin();
            nt p = nt_conv(nt_input(NT_F32, 5, (int64_t[]){1, C, S, S, S}, x), w, nullptr, (int[]){0, 0, 0}, nullptr, 1);
            p = flat ? nt_adds(nt_sub(nt_reshape(p, 3, (int64_t[]){S, S, S}), nt_input(NT_F32, 3, (int64_t[]){S, S, S}, f)), 20) : nt_adds(p, 20);
            nt ls = nt_const(0);
            for (int ax = 2; ax < 5; ax++) {
                int64_t lo[5] = {0}, hi[5] = {1, 1, S, S, S}, l2[5] = {0}, h2[5] = {1, 1, S, S, S};
                const int o = flat ? 2 : 0;
                lo[ax] = 1, h2[ax] = S - 1;
                nt d = nt_sub(nt_slice(p, lo + o, hi + o), nt_slice(p, l2 + o, h2 + o));
                ls = nt_add(ls, nt_sum_all(nt_square(d)));
            }
            nt_grad(ls, 1, &w, &gw);
            nt_out(ls, &l[a]), nt_out(gw, g[a]);
            nt_step_end();
            st[a] = nwc_store_bf16_last;
            unsetenv("NWC_STORE_BF16"), unsetenv("NWC_STORE_BF16_FEW");
            nt_free_all();
        }
        double e[3] = {0}, m = 0;
        for (int i = 0; i < C; i++) m += (double)g[0][i] * g[0][i], e[1] += ((double)g[1][i] - g[0][i]) * ((double)g[1][i] - g[0][i]), e[2] += ((double)g[2][i] - g[0][i]) * ((double)g[2][i] - g[0][i]);
        e[1] = sqrt(e[1] / m), e[2] = sqrt(e[2] / m);
        const int ok = e[1] < 2e-3 && e[2] > 10 * e[1] && st[2] > st[1];
        printf("  %s: gradient's error to f32: %.1e (%d stored bf16), as it was %.1e (%d); loss %g %g %g%s\n", flat ? "[d][h][w]" : "one channel", e[1], st[1], e[2], st[2], l[0], l[1], l[2], ok ? "" : " FAIL");
        bad |= !ok;
    }
    unsetenv("NWC_GEMM"), unsetenv("NWC_PREC");
    nwc_set_backend(nwc_backend_default()), nwc_jit_reset(), free(x), free(f);
    return bad;
}
NWC_TEST_F(store_bf16_few, NWC_T_QUICK | NWC_T_PLAIN);   /* (it sets NWC_GEMM itself) */
/* ... and only those: the maps of a norm over the cells that a mask of one channel marks, expanded to the map's, are stored bf16, not taken
   for fields for the mask's sake (lower.c few_mark): as many as with NWC_STORE_BF16_FEW=1 */
static int test_store_bf16_mask(void)
{
    if (!have_gpu()) return printf("  no GPU run time\n"), NWC_SKIP;
    enum { C = 8, S = 32, N = S * S * S };
    float *x = malloc(sizeof *x * N), *m = malloc(sizeof *m * N), g[3][C * C * 27], l[3];
    for (int i = 0; i < N; i++) x[i] = (float)sin(i * .37), m[i] = (float)(i % 3 != 0);
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_PREC", "f32", 1);
    nwc_set_backend(BK_GPU);
    int n[3];
    for (int a = 0; a < 3; a++) {
        if (a) setenv("NWC_STORE_BF16", "0.1", 1);
        if (a == 2) setenv("NWC_STORE_BF16_FEW", "1", 1);
        nwc_jit_reset(), nwc_store_bf16_last = 0;
        const int p[3] = {1, 1, 1};
        nt w[3], gw[3];
        for (int i = 0; i < 3; i++) {
            char nm[16];
            snprintf(nm, 16, "sbm.w%d", i), w[i] = nt_param(nm, 5, (int64_t[]){C, i ? C : 1, 3, 3, 3}), nt_init_he(w[i], 27 * (i ? C : 1), 5 + i);
        }
        nt_step_begin();
        nt k = nt_expand(nt_reshape(nt_input(NT_F32, 5, (int64_t[]){1, 1, S, S, S}, m), 3, (int64_t[]){1, 1, N}), 3, (int64_t[]){1, C, N});
        nt h = nt_conv(nt_input(NT_F32, 5, (int64_t[]){1, 1, S, S, S}, x), w[0], nullptr, p, nullptr, 1);
        for (int i = 1; i < 3; i++) {
            nt y = nt_reshape(h, 3, (int64_t[]){1, C, N}), c = nt_sum(k, 4u, 1), mu = nt_div(nt_sum(nt_mul(y, k), 4u, 1), c), d = nt_mul(nt_sub(y, mu), k), v = nt_div(nt_sum(nt_square(d), 4u, 1), c);
            h = nt_add(h, nt_conv(nt_reshape(nt_silu(nt_mul(nt_mul(d, nt_rsqrt(nt_adds(v, 1e-5))), k)), 5, (int64_t[]){1, C, S, S, S}), w[i], nullptr, p, nullptr, 1));
        }
        nt L = nt_mean_all(nt_square(h));
        nt_grad(L, 3, w, gw);
        nt_out(L, &l[a]), nt_out(gw[1], g[a]);
        nt_step_end();
        n[a] = nwc_store_bf16_last;
        nt_free_all();
    }
    unsetenv("NWC_STORE_BF16"), unsetenv("NWC_STORE_BF16_FEW"), unsetenv("NWC_GEMM"), unsetenv("NWC_PREC");
    double e = 0, s = 0;
    for (int i = 0; i < C * C * 27; i++) e += ((double)g[1][i] - g[0][i]) * ((double)g[1][i] - g[0][i]), s += (double)g[0][i] * g[0][i];
    const int ok = !n[0] && n[1] && n[1] == n[2] && sqrt(e / s) < 2e-2;
    printf("  norms over a mask: %d maps stored bf16, %d with every field too; gradient's error to f32 %.1e %s\n", n[1], n[2], sqrt(e / s), ok ? "ok" : "FAIL");
    return free(x), free(m), !ok;
}
NWC_TEST_F(store_bf16_mask, NWC_T_QUICK | NWC_T_PLAIN);
/* ... but never a sine's or cosine's argument: a phase of some 50 turns (a GEMM's output, through a map), forward and gradient */
static int test_store_bf16_phase(void)
{
    if (!have_gpu()) return printf("  store bf16 phase: no GPU run time\n"), 0;
    enum { N = 64, K = 32, M = 48 };
    static float A[N * K], B[K * M], R[N * M], o[2][2 * N * M + N * K];
    uint64_t h = 5;
    for (int i = 0; i < N * K; i++) h = nwc_hash(h, (uint64_t)i), A[i] = (float)(((double)(h >> 11) * 0x1p-53 - 0.5) * 8);
    for (int i = 0; i < K * M; i++) h = nwc_hash(h, (uint64_t)i), B[i] = (float)(((double)(h >> 11) * 0x1p-53 - 0.5) * 8);
    for (int i = 0; i < N * M; i++) h = nwc_hash(h, (uint64_t)i), R[i] = (float)((double)(h >> 11) * 0x1p-53 - 0.5);
    int nst = 0;
    for (int on = 0; on < 2; on++) {
        if (on) setenv("NWC_STORE_BF16", "0.000001", 1);
        nwc_set_backend(BK_GPU);
        const int64_t as[2] = {N, K}, bs[2] = {K, M}, rs[2] = {N, M};
        nt a = nt_param("a", 2, as);
        nt_param_set(a, A);
        nt_step_begin();
        nt b = nt_input(NT_F32, 2, bs, B), r = nt_input(NT_F32, 2, rs, R), u = nt_matmul(a, b);
        nt w = nt_muls(u, 2 * M_PI), s = nt_sin(w), c = nt_cos(w), g;
        nt q = nt_matmul(nt_mul(s, r), nt_permute(b, (int[]){1, 0}));   /* (a stored map beside them) */
        nt_grad(nt_add(nt_add(nt_sum_all(nt_mul(s, r)), nt_sum_all(nt_mul(nt_square(c), r))), nt_sum_all(nt_square(q))), 1, &a, &g);
        nt_out(nt_muls(s, 1.0), o[on]), nt_out(nt_muls(c, 1.0), o[on] + N * M), nt_out(g, o[on] + 2 * N * M);
        nt_step_end();
        if (on) nst = nwc_store_bf16_last;
        nt_free_all();
        unsetenv("NWC_STORE_BF16");
    }
    nwc_set_backend(BK_CPU);
    double e = 0, eg = 0, mg = 0;
    for (int i = 0; i < 2 * N * M; i++) e = fmax(e, fabs((double)o[1][i] - o[0][i]));
    for (int i = 2 * N * M; i < 2 * N * M + N * K; i++) eg = fmax(eg, fabs((double)o[1][i] - o[0][i])), mg = fmax(mg, fabs(o[0][i]));
    const int ok = nst >= 1 && e <= 1e-2 && eg <= 3e-2 * mg;
    printf("  store bf16 phase: %d temporaries stored bf16, sine and cosine off by %.1e, gradient / scale %.1e %s\n", nst, e, eg / mg, ok ? "ok" : "FAIL");
    return !ok;
}
NWC_TEST_F(store_bf16_phase, NWC_T_QUICK | NWC_T_PLAIN);
static int test_act_quant(void)
{
    int bad = 0;
    /* each format's error bound on y (of its largest value) */
    bad |= act_case("bf16", 0, 1, 3, 16, 8, 6, 1e-2, 0);
    bad |= act_case("fp8", 0, 1, 3, 16, 8, 6, 5e-2, 0);
    bad |= act_case("fp8", 1, 2, 8, 40, 16, 5, 5e-2, 0);
    bad |= act_case("mx4", 0, 1, 3, 16, 8, 6, 0.3, 0);
    bad |= act_case("mx4", 1, 2, 8, 40, 16, 5, 0.3, 0);
    return bad;
}
NWC_TEST_F(act_quant, NWC_T_QUICK | NWC_T_PLAIN);   /* (it sets NWC_ACT / NWC_GEMM itself, f32 the unset baseline) */
static int test_act_quant_epi(void)   /* (act_quant in three tests, side by side under nwc test -j) */
{
    int bad = 0;
    /* the producers' placement: conv 1's output stored by its epilogue (40 and 80 channels: two blocks, padding past 64) */
    bad |= act_case("bf16", 0, 1, 3, 16, 8, 6, 1e-2, 4);
    bad |= act_case("fp8", 0, 1, 3, 16, 8, 6, 8e-2, 4);   /* (the norm's output rounded too: nwc_act_staged) */
    bad |= act_case("fp8", 1, 2, 8, 40, 16, 5, 8e-2, 8);
    bad |= act_case("mx4", 0, 1, 3, 16, 8, 6, 0.3, 4);
    bad |= act_case("mx4", 1, 2, 8, 40, 16, 5, 0.3, 8);
    bad |= act_case("mx4", 1, 1, 4, 80, 24, 4, 0.3, 8);
    bad |= act_case("fp8", 1, 1, 3, 8, 16, 5, 8e-2, 4);   /* (8 channels staged: a lane a position) */
    return bad;
}
NWC_TEST_F(act_quant_epi, NWC_T_PLAIN);
static int test_act_quant_tp(void)
{
    int bad = 0;
    /* 32 and 96 channels: the e2m1 mma on tap pairs (conv_cu.c tp); conv 1 of stride 2: dx by the data gradient's parity phases
       (taps 1 or 2 an axis), on the block-scaled mma too */
    bad |= act_case("mx4", 1, 1, 8, 32, 32, 4, 0.3, 0);
    bad |= act_case("mx4", 1, 1, 8, 96, 32, 4, 0.3, 8);
    st_net = 1;
    bad |= act_case("mx4", 1, 1, 8, 32, 96, 3, 0.3, 0);
    bad |= act_case("fp8", 1, 1, 8, 32, 64, 3, 8e-2, 8);
    bad |= act_case("mx4", 1, 1, 8, 64, 32, 3, 0.3, 8);
    st_net = 0;
    /* a bias before the ReLU: conv 2's data gradient, masked, stored by its epilogue with its channel sums (the bias gradient) */
    bias_net = 1;
    bad |= act_case("mx4", 1, 2, 8, 32, 16, 4, 0.3, 0);
    bad |= act_case("mx4", 0, 1, 8, 40, 32, 4, 0.3, 0);
    bad |= act_case("fp8", 1, 2, 8, 64, 32, 4, 8e-2, 0);
    bias_net = 0;
    return bad;
}
NWC_TEST_F(act_quant_tp, NWC_T_PLAIN);

/* NWC_PREC's mixed formats (a pattern over the sites: activations, gradients, staged ones, weight operands) */
static int test_prec_mixed(void)
{
    int bad = 0;
    bad |= act_case("p84bf", 0, 1, 3, 16, 8, 6, 0.3, 0);
    bad |= act_case("pf48b", 1, 2, 8, 40, 16, 5, 0.3, 4);
    bad |= act_case("p4b8", 0, 1, 3, 16, 8, 6, 0.3, 4);
    bad |= act_case("pb8f4", 1, 2, 8, 40, 16, 5, 0.3, 8);
    bad |= act_case("p8f", 0, 1, 4, 80, 24, 4, 0.3, 8);
    return bad;
}
NWC_TEST_F(prec_mixed, NWC_T_QUICK);

/* the weight gradient on the block-scaled mma (NWC_ACT=mx4 / fp8, graph.c wg_mx): its operands rounded along x (g stochastically under
   NWC_ACT_SR), on the GPU against the reference's emulation (NWC_WG_MX=1); and the rounding's own error against f32. A conv of
   Ci -> Co (multiples of 32) at N x D x H x W, W not a multiple of 64 (a pair half past the row); gn: its input silu(gn(x)),
   an expression of a stored tensor the rounding evaluates (the GPU's float against the reference's double: 1e-2); conv: its input a
   1^3 conv's output, stored by it, and the GPU against itself with the prep's scalar loads (NWC_WGQ_VEC=0), bit for bit. z0: the
   conv's z padding 0 (x D + 2 planes: mega2's MEGA2_SLAB slabs); 2: and z-chunked (NWC_WGQ_ZCAP) */
/* a z-chunked weight gradient's texts (NWC_KSRC dir d, removed after): 1 if one stages g at its plane gz unclamped. value_fast loads
   it before gok masks it, and a chunk's last plane past g's read beyond g's buffer: CUDA 719 at mega2 P1024 where the plan put g at
   the arena's end (conv_cu.c wq staging) */
static int wg_gz_unclamped(const char *d)
{
    int bad = 0;
    DIR *dir = opendir(d);
    if (!dir) return 0;
    for (struct dirent *e; (e = readdir(dir));) {
        if (e->d_name[0] == '.') continue;
        char fn[600];
        snprintf(fn, sizeof fn, "%s/%s", d, e->d_name);
        FILE *f = fopen(fn, "r");
        if (f) {
            fseek(f, 0, SEEK_END);
            const long n = ftell(f);
            char *t = malloc((size_t)n + 1);
            fseek(f, 0, SEEK_SET);
            t[fread(t, 1, (size_t)n, f)] = 0;
            fclose(f);
            if (strstr(t, "gok = gz") && strstr(t, "= gz, ")) bad = 1;
            free(t);
        }
        unlink(fn);
    }
    closedir(dir);
    rmdir(d);
    return bad;
}
static int wg_case(const char *fmt, int sr, int N, int Ci, int Co, int D, int H, int W, int gn, int z0)
{
    const int64_t xs[5] = {N, Ci, D + (z0 ? 2 : 0), H, W}, ws[5] = {Co, Ci, 3, 3, 3}, ys[5] = {N, Co, D, H, W}, nw = Co * Ci * 27;
    const int64_t nx = N * Ci * xs[2] * H * W, ny = N * Co * D * H * W;
    float *x = malloc(sizeof(float) * (size_t)nx), *w = malloc(sizeof(float) * (size_t)nw), *r = malloc(sizeof(float) * (size_t)ny);
    float *o[3];
    char kd[] = "/tmp/nwc-wgzXXXXXX";
    int unclamped = 0;
    uint64_t h = 7;
    for (int64_t i = 0; i < nx; i++) h = nwc_hash(h, (uint64_t)i), x[i] = (float)((double)(h >> 11) * 0x1p-53 - 0.5);
    for (int64_t i = 0; i < nw; i++) h = nwc_hash(h, (uint64_t)i), w[i] = (float)(((double)(h >> 11) * 0x1p-53 - 0.5) * 0.1);
    for (int64_t i = 0; i < ny; i++) h = nwc_hash(h, (uint64_t)i), r[i] = (float)(((double)(h >> 11) * 0x1p-53 - 0.5) * (getenv("NWC_TEST_RSCALE") ? atof(getenv("NWC_TEST_RSCALE")) : 1e-3));
    if (getenv("NWC_TEST_ZERO")) {   /* (z-planes zero: g (ys) below plane D/2, x's (xs) from plane 2 D/3 - whole chunks of amax 0) */
        for (int64_t i = 0; i < ny; i++)
            if ((i / ((int64_t)H * W)) % D < D / 2) r[i] = 0.f;
        for (int64_t i = 0; i < nx; i++)
            if ((i / ((int64_t)H * W)) % xs[2] >= 2 * xs[2] / 3) x[i] = 0.f;
    }
    if (sr) setenv("NWC_ACT_SR", "1", 1);
    for (int c = 0; c < 3; c++) {   /* the reference emulating it, the GPU, the reference in f32 */
        o[c] = malloc(sizeof(float) * (size_t)nw);
        if (c < 2) setenv("NWC_ACT", fmt, 1), setenv("NWC_WG_MXPAD", "1", 1);
        if (c == 0) setenv("NWC_WG_MX", "1", 1);
        if (c == 1 || (c == 0 && gn == 2)) setenv("NWC_GEMM", "bf16", 1);
        if (c == 0 && gn == 2) setenv("NWC_WGQ_VEC", "0", 1);   /* (conv: the GPU against itself with the prep's scalar loads, bit for bit; z-chunked: its sums in another order, 1e-5) */
        if (c == 1 && gn == 2 && Ci == 32) setenv("NWC_WGQ_XD", "1", 1);
        if (c == 1 && z0 == 2) setenv("NWC_WGQ_ZCAP", getenv("NWC_TEST_ZCAP") ? getenv("NWC_TEST_ZCAP") : "64K", 1);   /* (and with the CONV rounding x itself, off by default) */
        if (c == 1) setenv("NWC_POISON", "1", 1);   /* (the temporaries NaN before their first writer: a read of what the prep did not write fails) */
        nwc_set_backend(c == 1 || (c == 0 && gn == 2) ? BK_GPU : BK_REF);
        if (c == 1 && z0 == 2 && mkdtemp(kd)) setenv("NWC_KSRC", kd, 1);   /* (the chunked kernels' texts: g's plane clamped, below) */
        nt W1 = nt_param("w", 5, ws);
        nt_param_set(W1, w);
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, xs, x), U = nt_input(NT_F32, 5, ys, r);
        if (gn == 1) X = nt_silu(nt_group_norm(X, 4, nullptr, nullptr, 1e-5));
        if (gn == 2) {   /* (x a conv's output, stored e4m3 / e2m1 by its epilogue: the prep's vector load of it) */
            nt W0 = nt_param("w0", 5, (int64_t[]){Ci, Ci, 1, 1, 1});
            nt_init_uniform(W0, -0.3, 0.3, 5);
            X = nt_conv(X, W0, nullptr, (int[]){0, 0, 0}, nullptr, 1);
        }
        nt y = nt_conv(X, W1, nullptr, (int[]){!z0, 1, 1}, nullptr, 1), g;
        nt_grad(nt_sum_all(nt_mul(y, U)), 1, (nt[]){W1}, &g);
        nt_out(g, o[c]);
        nt_step_end();
        nt_free_all();
        if (getenv("NWC_KSRC") && !strcmp(getenv("NWC_KSRC"), kd)) unclamped = wg_gz_unclamped(kd), unsetenv("NWC_KSRC");
        unsetenv("NWC_WG_MX"), unsetenv("NWC_GEMM"), unsetenv("NWC_ACT"), unsetenv("NWC_WG_MXPAD"), unsetenv("NWC_WGQ_VEC"), unsetenv("NWC_WGQ_XD"), unsetenv("NWC_WGQ_ZCAP"), unsetenv("NWC_POISON");
    }
    unsetenv("NWC_ACT_SR");
    nwc_set_backend(BK_CPU);
    double mx = 0, e1 = 0, e2 = 0;
    for (int64_t i = 0; i < nw; i++) {
        mx = fmax(mx, fabs(o[2][i]));
        const double a = fabs((double)o[0][i] - o[1][i]), b = fabs((double)o[0][i] - o[2][i]);
        e1 = a > e1 || a != a ? a : e1, e2 = b > e2 ? b : e2;
    }
    /* (the emulation 3-5e-2 from f32 at fp8, 1-2e-1 at mx4; bf16 operands, the wgrad not on the block-scaled mma, about 4e-3:
       65fdf56 read the conv geometry as int64, every wgrad ran bf16 and this passed against itself) */
    const int ok = e1 <= (gn == 2 ? (z0 == 2 ? 1e-5 : 0) : gn ? 1e-2 : 1e-4) * mx && e2 <= 0.3 * mx && e2 > 1e-2 * mx && !unclamped;
    if (unclamped) printf("  wgrad %s z-chunked: a kernel loads g at an unclamped plane gz (one past g's last at a chunk's end)\n", fmt);
    printf("  wgrad %s%s%s%s %dx%d %dx%dx%dx%d: gpu against the emulation %.1e, the emulation against f32 %.1e%s\n", fmt, sr ? "+sr" : "", gn == 2 ? " conv" : gn ? " gn" : "", z0 == 2 ? " zpad0+zcap" : z0 ? " zpad0" : "", Ci, Co,
           N, D, H, W, e1 / mx, e2 / mx, ok ? "" : " FAIL");
    for (int c = 0; c < 3; c++) free(o[c]);
    free(x), free(w), free(r);
    fflush(stdout);
    return !ok;
}
static int test_wg_mx(void)
{
    if (!have_gpu() || !nwc_gpu_has(GPU_MXMMA)) {
        printf("  skipped: no GPU with the block-scaled mma\n");
        return NWC_SKIP;
    }
    int bad = 0;
    for (int f = 0; f < 2; f++) {
        const char *fmt = f ? "fp8" : "mx4";
        bad |= wg_case(fmt, 0, 1, 32, 32, 5, 6, 40, 0, 0);
        bad |= wg_case(fmt, 1, 2, 64, 32, 6, 5, 70, 0, 0);
        bad |= wg_case(fmt, 1, 1, 32, 64, 9, 3, 128, 1, 0);
        bad |= wg_case(fmt, 1, 1, 16, 48, 5, 4, 64, 1, 0);   /* (other counts: padded to 32) */
        bad |= wg_case(fmt, 0, 1, 65, 24, 4, 5, 40, 0, 0);
        bad |= wg_case(fmt, 1, 1, 64, 32, 5, 4, 70, 2, 0);
        bad |= wg_case(fmt, 0, 2, 32, 64, 7, 19, 40, 2, 0);
        bad |= wg_case(fmt, 1, 1, 64, 32, 6, 5, 24, 0, 0);   /* (rows of 24: one block a row, zeros past it) */
        bad |= wg_case(fmt, 0, 1, 32, 64, 5, 7, 24, 2, 0);
        bad |= wg_case(fmt, 1, 1, 32, 32, 6, 5, 40, 2, 1);   /* (z pad 0: x two planes more) */
        bad |= wg_case(fmt, 0, 1, 48, 32, 9, 6, 70, 1, 1);
        bad |= wg_case(fmt, 1, 1, 32, 32, 13, 6, 40, 0, 2);   /* (and z-chunked) */
        /* (mega2 P1024's shape in small: 20 planes, z pad 0 (22 of x), 6 and 3 chunks, the last uneven; x a stored conv output) */
        for (int zc = 0; zc < 3; zc++) {
            setenv("NWC_TEST_ZCAP", zc == 0 ? "200K" : zc == 1 ? "400K" : "700K", 1);
            bad |= wg_case(fmt, zc & 1, 1, 32, 32, 20, 8, 64, zc == 2 ? 2 : 0, 2);
        }
        unsetenv("NWC_TEST_ZCAP");
        setenv("NWC_TEST_RSCALE", "1e-20", 1);   /* (g tiny: mega2 P1024's per-voxel loss gradient ~1/P^3; not subnormal - the GPU flushes those, the emulation not) */
        bad |= wg_case(fmt, 0, 1, 32, 32, 20, 8, 64, 0, 2);
        bad |= wg_case(fmt, 0, 1, 32, 32, 6, 5, 40, 0, 0);
        unsetenv("NWC_TEST_RSCALE");
        setenv("NWC_TEST_ZERO", "1", 1), setenv("NWC_TEST_ZCAP", "200K", 1);   /* (whole z-chunks of g and of x zero: amax 0) */
        bad |= wg_case(fmt, 1, 1, 32, 32, 20, 8, 64, 0, 2);
        bad |= wg_case(fmt, 0, 1, 32, 32, 20, 8, 64, 2, 2);
        unsetenv("NWC_TEST_ZERO"), unsetenv("NWC_TEST_ZCAP");
    }
    return bad;
}
NWC_TEST_F(wg_mx, NWC_T_QUICK | NWC_T_HW | NWC_T_PLAIN);   /* (sm_120a only: the block-scaled mma) */

/* emit.c qst_v32 (an e4m3 writer of 32-channel blocks reading its channels-last operands as vectors) against the tile writer
   (NWC_QST_V32=0), bit for bit: a training step of two convs with GroupNorm + SiLU, every site e4m3 ("* 88888", NWC_CONV_FP8=1), its weight gradients;
   then the same with NWC_ACT=mx4, NWC_QST_V32F4=1 (mx4 writers and operands) against =0 */
static int test_qst_v32(void)
{
    if (!have_gpu() || !nwc_gpu_has(GPU_MXMMA)) {
        printf("  skipped: no GPU with the block-scaled mma\n");
        return NWC_SKIP;
    }
    const int64_t xs[5] = {1, 32, 6, 7, 40}, ws[5] = {32, 32, 3, 3, 3};
    const int64_t nx = 32 * 6 * 7 * 40, nw = 32 * 32 * 27;
    float *x = malloc(sizeof(float) * (size_t)nx), *u = malloc(sizeof(float) * (size_t)nx), *o[2][2];
    uint64_t h = 11;
    for (int64_t i = 0; i < nx; i++) h = nwc_hash(h, (uint64_t)i), x[i] = (float)((double)(h >> 11) * 0x1p-53 - 0.5), u[i] = (float)((double)(h & 0xffff) / 65536.0 - 0.5);
    char sf[] = "/tmp/nwc-qv32-XXXXXX";   /* (mega ft's training line: every site e4m3, NWC_CONV_FP8) */
    const int fd = mkstemp(sf);
    if (fd < 0 || write(fd, "* 88888\n", 8) != 8) return printf("  FAIL: temp file\n"), 1;
    close(fd);
    int64_t nd = 0;
    for (int f = 0; f < 2; f++) {   /* (f 1: mx4 - NWC_ACT=mx4, its writers' v32 form (NWC_QST_V32F4) against the tile writer) */
    for (int m = 0; m < 2; m++) {
        if (f) setenv("NWC_GEMM", "bf16", 1), setenv("NWC_PREC", "auto", 1), setenv("NWC_ACT", "mx4", 1), setenv("NWC_QST_V32F4", m ? "1" : "0", 1);
        else setenv("NWC_GEMM", "bf16", 1), setenv("NWC_PREC", "auto", 1), setenv("NWC_PREC_SET", sf, 1), setenv("NWC_CONV_FP8", "1", 1);
        if (!m && !f) setenv("NWC_QST_V32", "0", 1);
        nwc_jit_reset();
        nwc_set_backend(BK_GPU);
        nt W0 = nt_param("w0", 5, ws), W1 = nt_param("w1", 5, ws);
        nt_init_uniform(W0, -0.1, 0.1, 3), nt_init_uniform(W1, -0.1, 0.1, 4);
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, xs, x), U = nt_input(NT_F32, 5, xs, u), g[2];
        nt hh = nt_silu(nt_group_norm(nt_conv(X, W0, nullptr, (int[]){1, 1, 1}, nullptr, 1), 32, nullptr, nullptr, 1e-5));
        nt z = nt_silu(nt_group_norm(nt_conv(hh, W1, nullptr, (int[]){1, 1, 1}, nullptr, 1), 32, nullptr, nullptr, 1e-5));
        nt_grad(nt_sum_all(nt_mul(z, U)), 2, (nt[]){W0, W1}, g);
        for (int j = 0; j < 2; j++) o[m][j] = malloc(sizeof(float) * (size_t)nw), nt_out(g[j], o[m][j]);
        nt_step_end();
        nt_free_all();
        unsetenv("NWC_GEMM"), unsetenv("NWC_PREC_SET"), setenv("NWC_PREC", "f32", 1), unsetenv("NWC_CONV_FP8"), unsetenv("NWC_QST_V32");
        unsetenv("NWC_ACT"), unsetenv("NWC_QST_V32F4");
    }
    int64_t n1 = 0;
    for (int j = 0; j < 2; j++)
        for (int64_t i = 0; i < nw; i++) n1 += memcmp(&o[0][j][i], &o[1][j][i], sizeof(float)) != 0;
    printf("  two convs, GroupNorm + SiLU, %s: weight gradients differing from the tile writer's: %lld of %lld%s\n", f ? "mx4" : "fp8", (long long)n1,
           (long long)(2 * nw), n1 ? " FAIL" : "");
    nd += n1;
    for (int m = 0; m < 2; m++) free(o[m][0]), free(o[m][1]);
    }
    unlink(sf);
    nwc_jit_reset();
    nwc_set_backend(BK_CPU);
    free(x), free(u);
    return nd != 0;
}
NWC_TEST_F(qst_v32, NWC_T_QUICK | NWC_T_HW | NWC_T_PLAIN);

/* run to run, bit for bit: the bias gradient summed by the stored format's writer (find_qsums: per-tile partials summed in
   order, no atomics) in a NWC_ACT=fp8 step on the GPU, three runs; the other gradients' run-to-run differences are reported */
const char *mcuda_backend(void);
static int test_qsum_determinism(void)
{
    if (!have_gpu() || strcmp(mcuda_backend(), "gpu")) return printf("  no GPU\n"), NWC_SKIP;
    enum { N = 2, Ci = 32, C1 = 64, C2 = 32, D = 20 };
    const int64_t V = (int64_t)D * (D + 1) * (D + 2), nin[4] = {N * Ci * V, C1 * Ci * 27, C2 * C1 * 27, N * C2 * V};
    const int64_t tot = nin[3] + nin[1] + nin[2] + nin[0] + C1;
    float *in[4], *o[3];
    uint64_t h = 5;
    for (int t = 0; t < 4; t++) {
        in[t] = malloc(sizeof(float) * (size_t)nin[t]);
        for (int64_t i = 0; i < nin[t]; i++) h = nwc_hash(h, (uint64_t)i), in[t][i] = (float)(((double)(h >> 11) * 0x1p-53 - 0.5) * (t == 0 ? 2 : 0.1));
    }
    setenv("NWC_ACT", "fp8", 1), setenv("NWC_GEMM", "f32", 1);   /* (f32: the stored gradient's own QST kernel sums it; bf16 the
                                                                     data gradient's epilogue does, lower.c dg_epi) */
    bias_net = 1, gn_net = 0;
    for (int r = 0; r < 3; r++) o[r] = malloc(sizeof(float) * (size_t)tot), net(BK_GPU, N, Ci, C1, C2, D, in, o[r]);
    bias_net = 0;
    unsetenv("NWC_ACT"), unsetenv("NWC_GEMM");
    nwc_set_backend(BK_CPU);
    int64_t nb = 0, no = 0;
    for (int r = 1; r < 3; r++)
        for (int64_t i = 0; i < tot; i++)
            if (memcmp(&o[0][i], &o[r][i], sizeof(float))) *(i >= tot - C1 ? &nb : &no) += 1;
    printf("  bias gradient: %lld values differ between runs; the rest: %lld\n", (long long)nb, (long long)no);
    for (int t = 0; t < 4; t++) free(in[t]);
    for (int r = 0; r < 3; r++) free(o[r]);
    return nb != 0;
}
NWC_TEST(qsum_determinism);

/* NWC_ACT=mx4 / fp8 alone (NWC_GEMM unset) on a GPU with the block-scaled mma: a conv net's training step runs its convs on it
   (mxf4 / mxf8 in their description, NWC_KLIST). NWC_ACT without NWC_GEMM once left the convs f32 FMA on operands stored
   in the format: the full winding net trained at 7.1 s a step on a 5060 Ti against auto's 2.2, and the tests' mx4 mode
   tested f32 convs */
static int test_act_mx_convs(void)
{
    if (!have_gpu() || !nwc_gpu_has(GPU_MXMMA)) {
        printf("  skipped: no GPU with the block-scaled mma\n");
        return NWC_SKIP;
    }
    nwc_set_backend(BK_GPU);
    int bad = 0;
    for (int f = 0; f < 2; f++) {
        const char *fmt = f ? "fp8" : "mx4", *want = f ? "mxf8" : "mxf4";
        char kl[512];
        snprintf(kl, sizeof kl, "%s/nwc-act-mx-klist-%d-%d", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", (int)getpid(), f);
        unlink(kl);
        setenv("NWC_ACT", fmt, 1), unsetenv("NWC_GEMM"), setenv("NWC_PREC", "f32", 1), setenv("NWC_KLIST", kl, 1);
        nwc_jit_reset();
        enum { C = 32, S = 16 };
        static float x[2 * C * S * S * S];
        for (int i = 0; i < 2 * C * S * S * S; i++) x[i] = (float)sin(i * 0.37);
        char nm[3][16];
        nt w[3];
        for (int l = 0; l < 3; l++) {   /* (the third 32 -> 64 at stride 2: e4m3 natively strided, lower.c str_mx) */
            snprintf(nm[l], 16, "amx%d_%d", f, l);
            w[l] = nt_param(nm[l], 5, (int64_t[]){l == 2 ? 2 * C : C, C, 3, 3, 3});
            nt_init_he(w[l], 27 * C, 200 + 3 * f + l);
        }
        const int pad[3] = {1, 1, 1}, str[3] = {2, 2, 2};
        float loss, g[3][2 * C * C * 27];
        nt_step_begin();
        nt h = nt_input(NT_F32, 5, (int64_t[]){2, C, S, S, S}, x);
        for (int l = 0; l < 3; l++) h = nt_relu(nt_conv(h, w[l], l == 2 ? str : nullptr, pad, nullptr, 1));
        nt ls = nt_mean_all(nt_square(h)), gs[3];
        nt_grad(ls, 3, w, gs);
        nt_out(ls, &loss), nt_out(gs[0], g[0]), nt_out(gs[1], g[1]), nt_out(gs[2], g[2]);
        nt_step_end();
        int nconv = 0, nmx = 0, nstr = 0;   /* (the strided forward: dconv 32x64 at 8^3) */
        FILE *fl = fopen(kl, "r");
        char line[1024];
        while (fl && fgets(line, sizeof line, fl))
            if (strstr(line, "conv") || strstr(line, "dgrad") || strstr(line, "wgrad")) {
                nconv++, nmx += strstr(line, want) != nullptr;
                nstr += strstr(line, "dconv mxf8 32x64 8x8x8") != nullptr;
            }
        if (fl) fclose(fl);
        unlink(kl);
        const char *gm = getenv("NWC_GEMM");
        printf("  NWC_ACT=%s: NWC_GEMM %s, %d conv kernels, %d of them %s, %d the strided forward on mxf8; loss %g\n", fmt, gm ? gm : "unset", nconv, nmx, want,
               nstr, loss);
        bad |= !nmx || !gm || strcmp(gm, "bf16") || !isfinite(loss) || (f && !nstr);
    }
    unsetenv("NWC_ACT"), unsetenv("NWC_GEMM"), unsetenv("NWC_KLIST");
    nwc_jit_reset();
    return bad;
}
NWC_TEST_F(act_mx_convs, NWC_T_QUICK | NWC_T_HW | NWC_T_PLAIN);   /* (it sets NWC_ACT itself; sm_120a: the block-scaled mma) */

/* under NWC_ACT=fp8 / mx4 a tensor of 1 to 3 channels - a net's input volume - is bf16 (graph.c nwc_act_quant): its conv and the
   weight gradient lie within bf16's rounding of f32's, on every backend; with NWC_ACT_FEW=0, as it was, fp8's and mx4's error shows
   (the test's own check); 4 channels keep the format */
static double few_err(const char *act, const char *few, int C, const float *x, int bk, float *y0, float *g0)
{
    enum { S = 16, O = 32, N = S * S * S };
    if (act) setenv("NWC_ACT", act, 1);
    else unsetenv("NWC_ACT");
    if (few) setenv("NWC_ACT_FEW", few, 1);
    else unsetenv("NWC_ACT_FEW");
    unsetenv("NWC_GEMM"), setenv("NWC_PREC", "f32", 1);
    nwc_set_backend(bk), nwc_jit_reset();
    char nm[16];
    snprintf(nm, sizeof nm, "few%d", C);
    nt w = nt_param(nm, 5, (int64_t[]){O, C, 3, 3, 3}), g;
    nt_init_he(w, 27 * C, 77);
    float *y = malloc(sizeof *y * O * N), *gw = malloc(sizeof *gw * O * (size_t)C * 27);
    nt_step_begin();
    nt h = nt_conv(nt_input(NT_F32, 5, (int64_t[]){1, C, S, S, S}, x), w, nullptr, (int[]){1, 1, 1}, nullptr, 1);
    nt_grad(nt_sum_all(nt_square(h)), 1, &w, &g);
    nt_out(h, y), nt_out(g, gw);
    nt_step_end();
    double e = 0, m = 0, eg = 0, mg = 0;
    if (!act) memcpy(y0, y, sizeof *y * O * N), memcpy(g0, gw, sizeof *gw * O * (size_t)C * 27);
    for (int i = 0; i < O * N; i++) e += ((double)y[i] - y0[i]) * ((double)y[i] - y0[i]), m += (double)y0[i] * y0[i];
    for (int i = 0; i < O * C * 27; i++) eg += ((double)gw[i] - g0[i]) * ((double)gw[i] - g0[i]), mg += (double)g0[i] * g0[i];
    free(y), free(gw);
    return fmax(sqrt(e / m), sqrt(eg / mg));
}
static int test_act_few(void)
{
    enum { S = 16, O = 32, N = S * S * S };
    int bad = 0;
    float *x = malloc(sizeof *x * 4 * N), *y0 = malloc(sizeof *y0 * O * N), *g0 = malloc(sizeof *g0 * O * 4 * 27);
    uint64_t h = 5;
    for (int i = 0; i < 4 * N; i++) h = nwc_hash(h, (uint64_t)i), x[i] = (float)((double)(h >> 11) * 0x1p-52 - 1);
    static const int cs[3] = {1, 3, 4};
    for (int b = 0; b < 2 + have_gpu(); b++)
        for (int c = 0; c < 3; c++) {
            const int bk = b == 0 ? BK_REF : b == 1 ? BK_CPU : BK_GPU, C = cs[c];
            few_err(nullptr, nullptr, C, x, bk, y0, g0);
            const double bf = few_err("bf16", nullptr, C, x, bk, y0, g0), e8 = few_err("fp8", nullptr, C, x, bk, y0, g0), e4 = few_err("mx4", nullptr, C, x, bk, y0, g0),
                         o8 = few_err("fp8", "0", C, x, bk, y0, g0), o4 = few_err("mx4", "0", C, x, bk, y0, g0);
            const int few = C < 4, no = !(o8 > 3 * bf) || !(o4 > o8) || (few ? !(e8 <= .02) || !(e4 < o4) || !(e8 < o8) : e8 != o8 || e4 != o4);
            printf("  %s, %d channels: error to f32 bf16 %.2g, fp8 %.2g (as it was %.2g), mx4 %.2g (%.2g)%s\n", b == 0 ? "ref" : b == 1 ? "cpu" : "gpu", C, bf, e8, o8, e4, o4, no ? " FAIL" : "");
            bad |= no;
        }
    unsetenv("NWC_ACT"), unsetenv("NWC_ACT_FEW"), unsetenv("NWC_GEMM"), unsetenv("NWC_PREC");
    nwc_set_backend(nwc_backend_default()), nwc_jit_reset();
    free(x), free(y0), free(g0);
    return bad;
}
NWC_TEST_F(act_few, NWC_T_QUICK | NWC_T_PLAIN);   /* (it sets NWC_ACT itself) */

/* NWC_GEMM=bf16: a tensor an elementwise map writes and only bf16 GEMMs read (the forward's and, through a transpose, the weight
   gradient's) stored bf16 (lower.c gemm_bf16_store): the loss and gradients the same to the bit as stored f32 */
static int test_gemm_bf16_store(void)
{
    if (!have_gpu()) {
        printf("  skipped: no GPU\n");
        return NWC_SKIP;
    }
    nwc_set_backend(BK_GPU);
    enum { B = 4, M = 96, K = 64, N = 80 };
    static float x[B * M * K];
    for (int i = 0; i < B * M * K; i++) x[i] = (float)sin(i * 0.37) * 1.7f;
    nt w1 = nt_param("gbs_w1", 2, (int64_t[]){K, N}), w2 = nt_param("gbs_w2", 2, (int64_t[]){N, K});
    nt_init_he(w1, K, 301), nt_init_he(w2, N, 302);
    float loss[2], g[2][2][K * N];
    int nb[2];
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_PREC", "f32", 1), unsetenv("NWC_ACT");
    for (int r = 0; r < 2; r++) {
        setenv("NWC_GEMM_BF16_STORE", r ? "1" : "0", 1);
        nwc_jit_reset();
        nt_step_begin();
        nt h = nt_input(NT_F32, 3, (int64_t[]){B, M, K}, x);
        nt a = nt_silu(h);                                   /* (elementwise, read by the GEMM and the weight gradient) */
        nt y = nt_matmul(a, w1);
        nt z = nt_matmul(nt_mul(nt_silu(y), y), w2);         /* (a product only GEMMs read: fc2's input) */
        nt ls = nt_mean_all(nt_square(z)), ws[2] = {w1, w2}, gs[2];
        nt_grad(ls, 2, ws, gs);
        nt_out(ls, &loss[r]), nt_out(gs[0], g[r][0]), nt_out(gs[1], g[r][1]);
        nt_step_end();
        nb[r] = nwc_gemm_bf16_last;
    }
    unsetenv("NWC_GEMM_BF16_STORE"), unsetenv("NWC_GEMM"), unsetenv("NWC_PREC");
    nwc_jit_reset();
    const int same = !memcmp(&loss[0], &loss[1], sizeof loss[0]) && !memcmp(g[0], g[1], sizeof g[0]);
    printf("  stored bf16: %d tensors (off: %d); loss %.9g / %.9g, gradients %s\n", nb[1], nb[0], loss[0], loss[1], same ? "the same bits" : "DIFFER");
    return !same || nb[1] < 1 || nb[0] != 0 || !isfinite(loss[0]);
}
NWC_TEST_F(gemm_bf16_store, NWC_T_QUICK | NWC_T_PLAIN);   /* (it sets NWC_GEMM itself) */

/* the fp8 stores encode y itself where they quantized then encoded (enc(q(y)) = enc(y), mx_codec): the same bytes, so the same
   outputs bit for bit, against the kernels with the quantize (nwc_q8_requant); the plain and staged-norm nets, stride 2, a bias,
   so the direct convs' epilogues, the data gradient's, the GEMMs' stores and the weight packs all run both ways */
static int q8_case(int N, int Ci, int C1, int C2, int D, int gn, int st, int bias)
{
    gn_net = gn, st_net = st, bias_net = bias;
    const int64_t V = (int64_t)D * (D + 1) * (D + 2), VX = st ? 8 * V : V;
    const int64_t nin[4] = {N * Ci * VX, C1 * Ci * 27, C2 * C1 * 27, N * C2 * V};
    const int64_t tot = N * C2 * V + C1 * Ci * 27 + C2 * C1 * 27 + N * Ci * VX + (bias ? C1 : 0);
    float *in[4], *o[2] = {calloc((size_t)tot, sizeof(float)), calloc((size_t)tot, sizeof(float))};
    uint64_t h = 5;
    for (int t = 0; t < 4; t++) {
        in[t] = malloc(sizeof(float) * (size_t)nin[t]);
        const double sc = t == 0 ? 2 : t == 3 ? 1e-3 : 1 / sqrt(27.0 * (t == 1 ? Ci : C1));
        for (int64_t i = 0; i < nin[t]; i++) h = nwc_hash(h, (uint64_t)i), in[t][i] = (float)(((double)(h >> 11) * 0x1p-53 - 0.5) * sc);
    }
    int bad = 0;
    for (int g = 0; g < 4; g++) {   /* (fp8, then mx4: its writers' e2m1 codes too) */
        setenv("NWC_ACT", g < 2 ? "fp8" : "mx4", 1);
        setenv("NWC_GEMM", g % 2 ? "bf16" : "f32", 1);
        for (int r = 0; r < 2; r++) nwc_q8_requant = r, net(BK_GPU, N, Ci, C1, C2, D, in, o[r]);
        nwc_q8_requant = 0;
        int64_t nd = 0;
        for (int64_t i = 0; i < tot; i++) nd += memcmp(&o[0][i], &o[1][i], sizeof(float)) != 0;
        printf("  %s%s%s%s %d->%d->%d %s gemm: %lld of %lld differ%s\n", g < 2 ? "fp8" : "mx4", gn ? " gn" : "", st ? " s2" : "", bias ? " b" : "", Ci, C1, C2,
               g % 2 ? "bf16" : "f32", (long long)nd, (long long)tot, nd ? " FAIL" : "");
        bad |= nd != 0;
    }
    unsetenv("NWC_ACT"), unsetenv("NWC_GEMM");
    gn_net = st_net = bias_net = 0;
    nwc_set_backend(BK_CPU);
    for (int t = 0; t < 4; t++) free(in[t]);
    free(o[0]), free(o[1]);
    fflush(stdout);
    return bad;
}
static int test_q8_store_bytes(void)
{
    if (!have_gpu()) return NWC_SKIP;
    int bad = 0;
    bad |= q8_case(1, 3, 16, 8, 6, 0, 0, 0);
    bad |= q8_case(2, 8, 40, 16, 5, 8, 0, 0);
    bad |= q8_case(1, 8, 32, 64, 3, 8, 1, 0);
    bad |= q8_case(2, 8, 64, 32, 4, 0, 0, 1);
    return bad;
}
NWC_TEST_F(q8_store_bytes, NWC_T_PLAIN);   /* (it sets NWC_ACT / NWC_GEMM itself) */
/* the mx4 stores encode y itself (enc(dec(enc(y))) = enc(y): mx_codec) - the block's scale comes from y before either, so it is the
   same too: adversarial blocks through the GPU writers (the v32 thread-a-block form and the tile form) against the
   quantize-first kernels (nwc_q8_requant), every byte: a block max just under and at each power of two of e2m1's top (6 * 2^k
   (1 - 2^-24), 6 * 2^k, 5.9 rounding up to 6), the grid's ties (0.25, 0.75 ... 5 of the scale) and their neighbours,
   saturation (values past 6 of the scale), maxima at FLT_MIN and below (a flushed block), all zero, -0, Inf and NaN */
static void q4_blocks(float *x, int64_t npos)
{
    uint64_t h = 3;
    for (int64_t p = 0; p < npos; p++) {
        const int kind = (int)(p % 12), k = (int)(p / 12 % 40) - 20;   /* (k: the block's power of two) */
        const float sc = ldexpf(1.f, k);
        for (int c = 0; c < 32; c++) {
            h = nwc_hash(h, (uint64_t)(p * 32 + c));
            const float r = (float)((double)(h >> 11) * 0x1p-53 * 2 - 1);
            static const float ties[16] = {.25f, .75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f, -.25f, -.75f, -1.25f, -2.5f, -5.f, .2499999f, .2500001f, 4.999999f, 5.000001f};
            float v = r * 6 * sc;
            switch (kind) {
            case 0: v = c == 7 ? 6 * sc * (1 - 0x1p-24f) : v * .9f; break;
            case 1: v = c == 3 ? -6 * sc : v * .99f; break;
            case 2: v = c == 0 ? 5.9f * sc : v * .9f; break;
            case 3: v = ties[c % 16] * sc * (c == 31 ? 1.2f : 1); break;
            case 4: v = c == 5 ? 6 * sc * 1.0000001f : v; break;
            case 5: v = c < 2 ? 7 * sc : v; break;
            case 6: v = r * 0x1p-127f; break;
            case 7: v = c == 9 ? 0x1p-126f : r * 0x1p-126f; break;
            case 8: v = c % 2 ? -0.f : 0.f; break;
            case 9: v = c == 4 ? INFINITY : v; break;
            case 10: v = c == 6 ? NAN : v; break;
            default: v = c == 31 ? 3 * sc * (1 + 0x1p-23f) : v * .5f; break;
            }
            x[c * npos + p] = v;
        }
    }
}
static int test_q4_store_blocks(void)
{
    if (!have_gpu() || !nwc_gpu_has(GPU_MXMMA)) return NWC_SKIP;   /* (NWC_PREC=auto's mx4 operands: the block-scaled mma's) */
    const int64_t sh[5] = {1, 32, 4, 6, 20}, npos = 4 * 6 * 20, n = 32 * npos;
    float *x = malloc(sizeof(float) * (size_t)n), *w = calloc(32 * 32, sizeof(float)), *o[2][2];
    q4_blocks(x, npos);
    for (int i = 0; i < 32; i++) w[i * 32 + i] = 1;   /* (identity 1x1 convs: the first's epilogue stores x's blocks, the second reads codes) */
    /* (a per-channel factor on the stored codes: the v32 / tile writer's blocks, maxima pushed to 6 * 2^k's neighbours and ties) */
    static const float gf[32] = {1, .75f, 1.0000001f, 5.9f / 6, 1.25f, -1, .5f, 0x1p-130f, 3, 1.5f, .9999999f, 2.5f / 3, 1.75f, 5.f / 6, 7.f / 6, 1e30f,
                                 1, .25f, 6, 1.0833333f, .625f, -.75f, 1.1666666f, 0x1p-126f, 4.f / 3, .3333333f, 0, -0.f, 1.2f, .8f, 1.4f, 11.f / 12};
    setenv("NWC_ACT", "mx4", 1), setenv("NWC_PREC", "auto", 1), setenv("NWC_GEMM", "bf16", 1);
    int bad = 0;
    for (int v = 0; v < 2; v++) {   /* (v 0: the v32 writer; 1: NWC_QST_V32=0, the tile form) */
        if (v) setenv("NWC_QST_V32", "0", 1);
        for (int r = 0; r < 2; r++) {
            nwc_q8_requant = r;
            nwc_jit_reset();
            nwc_set_backend(BK_GPU);
            nt W = nt_param("w", 5, (int64_t[]){32, 32, 1, 1, 1}), G = nt_param("g", 5, (int64_t[]){1, 32, 1, 1, 1});
            nt_param_set(W, w), nt_param_set(G, gf);
            nt_step_begin();
            nt h = nt_conv(nt_input(NT_F32, 5, sh, x), W, nullptr, (int[]){0, 0, 0}, nullptr, 1);
            nt y = nt_mul(h, nt_expand(G, 5, sh));
            o[v][r] = malloc(sizeof(float) * (size_t)n * 2);
            nt_out(nt_conv(h, W, nullptr, (int[]){0, 0, 0}, nullptr, 1), o[v][r]);
            nt_out(nt_conv(y, W, nullptr, (int[]){0, 0, 0}, nullptr, 1), o[v][r] + n);
            nt_step_end();
            nt_free_all();
        }
        nwc_q8_requant = 0;
        int64_t nd = 0, nn = 0;
        for (int64_t i = 0; i < 2 * n; i++) nd += memcmp(&o[v][0][i], &o[v][1][i], sizeof(float)) != 0, nn += o[v][0][i] != o[v][0][i];
        printf("  %s writer: %lld of %lld values differ from the quantize-first kernels' (%lld NaN)%s\n", v ? "tile" : "v32", (long long)nd, (long long)(2 * n), (long long)nn,
               nd ? " FAIL" : "");
        bad |= nd != 0;
    }
    unsetenv("NWC_ACT"), unsetenv("NWC_QST_V32"), unsetenv("NWC_GEMM"), setenv("NWC_PREC", "f32", 1);
    nwc_jit_reset();
    nwc_set_backend(BK_CPU);
    for (int v = 0; v < 2; v++) free(o[v][0]), free(o[v][1]);
    free(x), free(w);
    return bad;
}
NWC_TEST_F(q4_store_blocks, NWC_T_QUICK | NWC_T_PLAIN | NWC_T_HW);   /* (it sets NWC_ACT itself) */

/* a stored format's writer computing its operand, an elementwise node read by other kernels too (lower.c qabs): the stem and the
   residual block of mega's WSM encoder at 192^3 (conv, channel LayerNorm, ReLU; a residual add), fp8, inference. The norm's map
   kernel wrote its f32 output and the writer read it back (k5 + k6, k16 + k23 of an ink window, 7.6 and 9.8 ms); the writer
   computes it, stores it f32 for its other readers and in its format. The same bits as with the map kernel (NWC_NO_QABS=1) */
static nt qa_cln(nt x, nt g, nt b)
{
    int64_t s[5];
    for (int i = 0; i < 5; i++) s[i] = nt_dim(x, i);
    nt c = nt_sub(x, nt_mean(x, 2, 1));
    nt y = nt_mul(c, nt_rsqrt(nt_adds(nt_mean(nt_mul(c, c), 2, 1), 1e-5)));
    return nt_add(nt_mul(y, nt_expand(g, 5, s)), nt_expand(b, 5, s));
}
static void qa_net(int D, float *const *w, float *o, int64_t *nk, int cat)   /* (cat: s read only by a strided conv and a concat) */
{
    const int64_t C = 32, xs[5] = {1, 1, D, D, D + 2};
    nwc_set_backend(BK_GPU);
    nt W[4], G[3], B[3];
    for (int i = 0; i < 4; i++) {
        char nm[8];
        snprintf(nm, sizeof nm, "w%d", i);
        W[i] = nt_param(nm, 5, (int64_t[]){C, i ? C : 1, 3, 3, 3}), nt_param_set(W[i], w[i]);
    }
    for (int i = 0; i < 3; i++) {
        char nm[8];
        snprintf(nm, sizeof nm, "g%d", i), G[i] = nt_param(nm, 5, (int64_t[]){1, C, 1, 1, 1}), nt_param_set(G[i], w[4] + 2 * C * i);
        snprintf(nm, sizeof nm, "b%d", i), B[i] = nt_param(nm, 5, (int64_t[]){1, C, 1, 1, 1}), nt_param_set(B[i], w[4] + 2 * C * i + C);
    }
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, xs, w[5]);
    const int pd[3] = {1, 1, 1};
    nt a = nt_relu(qa_cln(nt_conv(X, W[0], nullptr, pd, nullptr, 1), G[0], B[0]));
    nt h = nt_relu(qa_cln(nt_conv(a, W[1], nullptr, pd, nullptr, 1), G[1], B[1]));
    nt s = nt_relu(nt_add(qa_cln(nt_conv(h, W[2], nullptr, pd, nullptr, 1), G[2], B[2]), a));
    if (cat) {   /* (s's f32 then read by nothing: its e4m3 writer stores only that) */
        nt ys = nt_conv(s, W[3], (int[]){2, 2, 2}, pd, nullptr, 1);
        nt y2 = nt_conv(nt_concat(2, (nt[]){nt_relu(nt_conv(a, W[3], nullptr, pd, nullptr, 1)), s}, 1), nt_concat(2, (nt[]){W[3], W[2]}, 1), nullptr, pd, nullptr, 1);
        nt_out(ys, o), nt_out(y2, o + nt_numel(ys));
        nt_step_end();
        if (nk) *nk = nt_mem_last().kernels;
        nt_free_all();
        return;
    }
    nt pl = nt_avg_pool(s, (int[]){2, 2, 2}, nullptr, nullptr);   /* (a reader before the writer: built at the map's place) */
    nt y = nt_conv(s, W[3], nullptr, pd, nullptr, 1);
    /* (a strided conv reading s stored e4m3, and a concat of s with another map stored for a conv: its writer reads s's
       e4m3 for s's channels, lower.c find_qcat - mega's decoder) */
    nt ys = nt_conv(s, W[3], (int[]){2, 2, 2}, pd, nullptr, 1);
    nt y2 = nt_conv(nt_concat(2, (nt[]){nt_relu(y), s}, 1), nt_concat(2, (nt[]){W[3], W[2]}, 1), nullptr, pd, nullptr, 1);
    nt_out(y, o), nt_out(s, o + nt_numel(y)), nt_out(pl, o + 2 * nt_numel(y));
    nt_out(ys, o + 2 * nt_numel(y) + nt_numel(pl)), nt_out(y2, o + 2 * nt_numel(y) + nt_numel(pl) + nt_numel(ys));
    nt_step_end();
    if (nk) *nk = nt_mem_last().kernels;
    nt_free_all();
}
/* an up-convolution whose channels are in voxel order ([s^3][c], c 32), its shuffle and a skip in one concat stored for a conv, as
   mega's resenc decoder: its output channels-last (lower.c cl_split, NWC_CL_SPLIT=0: row-major) gives the same values */
static void up_net(int D, float *const *w, float *o, int split)
{
    const int64_t C = 32, h = D / 2;
    const int pd[3] = {1, 1, 1};
    setenv("NWC_CL_SPLIT", split ? "1" : "0", 1);
    nwc_set_backend(BK_GPU);
    nt W0 = nt_param("w0", 5, (int64_t[]){C, 8, 3, 3, 3}), W1 = nt_param("w1", 5, (int64_t[]){8 * C, C, 1, 1, 1});
    nt W2 = nt_param("w2", 5, (int64_t[]){C, 2 * C, 3, 3, 3});
    nt_param_set(W0, w[1]), nt_param_set(W1, w[2]), nt_param_set(W2, w[3]);
    nt_step_begin();
    nt x = nt_input(NT_F32, 5, (int64_t[]){1, 8, D, D, D}, w[0]);
    nt s = nt_relu(nt_conv(x, W0, nullptr, pd, nullptr, 1));
    nt u = nt_reshape(nt_conv(nt_avg_pool(s, (int[]){2, 2, 2}, nullptr, nullptr), W1, nullptr, nullptr, nullptr, 1), 8, (int64_t[]){1, 2, 2, 2, C, h, h, h});
    u = nt_reshape(nt_permute(u, (int[]){0, 4, 5, 1, 6, 2, 7, 3}), 5, (int64_t[]){1, C, D, D, D});
    nt_out(nt_conv(nt_concat(2, (nt[]){u, s}, 1), W2, nullptr, pd, nullptr, 1), o);
    nt_step_end();
    nt_free_all();
    unsetenv("NWC_CL_SPLIT");
}
static int test_upconv_cl(void)
{
    if (!have_gpu()) return NWC_SKIP;
    const int D = 32;
    const int64_t C = 32, V = (int64_t)D * D * D, nw[4] = {8 * V, C * 8 * 27, 8 * C * C, C * 2 * C * 27}, no = C * V;
    float *w[4], *o[2] = {calloc((size_t)no, sizeof(float)), calloc((size_t)no, sizeof(float))};
    uint64_t h = 23;
    for (int t = 0; t < 4; t++) {
        w[t] = malloc(sizeof(float) * (size_t)nw[t]);
        const double sc = t == 0 ? 2 : t == 1 ? 0.14 : t == 2 ? 0.35 : 0.05;
        for (int64_t i = 0; i < nw[t]; i++) h = nwc_hash(h, (uint64_t)i), w[t][i] = (float)(((double)(h >> 11) * 0x1p-53 - 0.5) * sc);
    }
    int bad = 0;
    for (int a = 0; a < 2; a++) {
        setenv("NWC_ACT", a ? "mx4" : "fp8", 1), setenv("NWC_GEMM", "bf16", 1);
        for (int r = 0; r < 2; r++) up_net(D, w, o[r], !r);
        unsetenv("NWC_ACT"), unsetenv("NWC_GEMM");
        nwc_set_backend(BK_CPU);
        int64_t nd = 0;
        double ma = 0;
        for (int64_t i = 0; i < no; i++) nd += memcmp(&o[0][i], &o[1][i], sizeof(float)) != 0, ma = fmax(ma, fabs(o[0][i]));
        const int f = nd || !(ma > 0.01);
        printf("  NWC_ACT=%s: %lld of %lld values differ (largest %.3g)%s\n", a ? "mx4" : "fp8", (long long)nd, (long long)no, ma, f ? " FAIL" : "");
        bad |= f;
    }
    for (int t = 0; t < 4; t++) free(w[t]);
    free(o[0]), free(o[1]);
    return bad;
}
NWC_TEST_F(upconv_cl, NWC_T_PLAIN);   /* (it sets NWC_ACT / NWC_GEMM itself) */

/* the writer of a concat's block codes, its channel loop once a run of blocks (emit.c qst_runs) against one loop that branches at
   every channel (NWC_QST_RUNS=0): the same bytes. Pieces of whole blocks (32 + 32, 64 + 32 + 32) and not (48 + 16: the second
   block's select stays), one an upsampled map, one normed with a scale and shift */
static void runs_net(int D, const int *pc, int np, const float *x, float *o)
{
    const int pd[3] = {1, 1, 1};
    nwc_set_backend(BK_GPU);
    nt W[3], G[3], B[3], q[3];
    int C = 0;
    for (int i = 0; i < np; i++) {
        char nm[3][4] = {{'r', (char)('0' + i)}, {'s', (char)('0' + i)}, {'t', (char)('0' + i)}};
        W[i] = nt_param(nm[0], 5, (int64_t[]){pc[i], 8, 3, 3, 3}), nt_init_he(W[i], 8 * 27, 3 + i);
        G[i] = nt_param(nm[1], 1, (int64_t[]){pc[i]}), B[i] = nt_param(nm[2], 1, (int64_t[]){pc[i]});
        nt_init_uniform(G[i], 0.8, 1.2, 9 + i), nt_init_uniform(B[i], -0.1, 0.1, 19 + i), C += pc[i];
    }
    nt W2 = nt_param("rz", 5, (int64_t[]){32, C, 3, 3, 3});
    nt_init_he(W2, C * 27, 31);
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){1, 8, D, D, D}, x);
    for (int i = 0; i < np; i++) {
        if (!i) q[i] = nt_upsample_linear(nt_conv(X, W[i], (int[]){2, 2, 2}, pd, nullptr, 1), (int64_t[]){D, D, D}, 0);
        else q[i] = nt_silu(nt_group_norm(nt_conv(X, W[i], nullptr, pd, nullptr, 1), pc[i] / 8, G[i], B[i], 1e-5));
    }
    nt_out(nt_conv(nt_concat(np, q, 1), W2, nullptr, pd, nullptr, 1), o);
    nt_step_end();
    nt_free_all();
}
static int test_qst_runs(void)
{
    if (!have_gpu()) return NWC_SKIP;
    enum { D = 24, V = D * D * D };
    static const int pc[3][3] = {{32, 32}, {64, 32, 32}, {48, 16}};
    float *x = malloc(sizeof(float) * 8 * V), *o[2] = {malloc(sizeof(float) * 32 * V), malloc(sizeof(float) * 32 * V)};
    for (int i = 0; i < 8 * V; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    int bad = 0;
    setenv("NWC_GEMM", "bf16", 1);
    for (int m = 0; m < 6; m++) {
        setenv("NWC_ACT", m & 1 ? "mx4" : "fp8", 1);
        const int *c = pc[m / 2], np = c[2] ? 3 : 2;
        for (int r = 0; r < 2; r++) {
            if (r) unsetenv("NWC_QST_RUNS");
            else setenv("NWC_QST_RUNS", "0", 1);
            nwc_jit_reset(), runs_net(D, c, np, x, o[r]);
        }
        int nd = 0, nz = 0;
        for (int i = 0; i < 32 * V; i++) nd += memcmp(&o[0][i], &o[1][i], 4) != 0, nz += o[0][i] != 0;
        const int f = nd || nz < 16 * V;
        printf("  %s %d + %d + %d: %d of %d values differ%s\n", m & 1 ? "mx4" : "fp8", c[0], c[1], c[2], nd, 32 * V, f ? " FAIL" : "");
        bad |= f;
    }
    unsetenv("NWC_ACT"), unsetenv("NWC_GEMM");
    nwc_jit_reset(), nwc_set_backend(BK_CPU);
    free(x), free(o[0]), free(o[1]);
    return bad;
}
NWC_TEST_F(qst_runs, NWC_T_PLAIN);   /* (it sets NWC_ACT / NWC_GEMM itself) */

/* a writer's values in registers (emit.c qst_reg) or through a tile's shared memory, its codes stored in words or one each
   (NWC_QST_PACK): the same bytes, bf16 blocks of 8, 16 and 32 channels and e4m3 of 32, one tensor or a concat */
static int test_qst_reg(void)
{
    if (!have_gpu()) return NWC_SKIP;
    enum { D = 24, V = D * D * D };
    static const int pc[5][2] = {{8}, {16}, {32}, {32, 32}, {48, 48}};
    float *x = malloc(sizeof(float) * 8 * V), *o[3];
    for (int i = 0; i < 3; i++) o[i] = malloc(sizeof(float) * 32 * V);
    for (int i = 0; i < 8 * V; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    int bad = 0;
    setenv("NWC_GEMM", "bf16", 1);
    for (int m = 0; m < 10; m++) {
        setenv("NWC_ACT", m & 1 ? "fp8" : "bf16", 1);
        const int *c = pc[m / 2];
        for (int r = 0; r < 3; r++) {
            setenv("NWC_QST_REG", r == 2 ? "1" : "0", 1), setenv("NWC_QST_PACK", r ? "1" : "0", 1);
            nwc_jit_reset(), runs_net(D, c, c[1] ? 2 : 1, x, o[r]);
        }
        int nd[3] = {0}, nz = 0;
        for (int i = 0; i < 32 * V; i++) {
            for (int r = 1; r < 3; r++) nd[r] += memcmp(&o[0][i], &o[r][i], 4) != 0;
            nz += o[0][i] != 0;
        }
        const int f = nd[1] || nd[2] || nz < 16 * V;
        printf("  %s %d + %d: of %d values %d differ with the codes in words, %d from registers%s\n", m & 1 ? "fp8" : "bf16", c[0], c[1], 32 * V, nd[1], nd[2], f ? " FAIL" : "");
        bad |= f;
    }
    unsetenv("NWC_ACT"), unsetenv("NWC_GEMM"), unsetenv("NWC_QST_REG"), unsetenv("NWC_QST_PACK");
    nwc_jit_reset(), nwc_set_backend(BK_CPU);
    free(x);
    for (int i = 0; i < 3; i++) free(o[i]);
    return bad;
}
NWC_TEST_F(qst_reg, NWC_T_PLAIN);   /* (it sets NWC_ACT / NWC_GEMM itself) */

static int qst_absorb1(const char *act)
{
    const int D = 32;
    const int64_t C = 32, V = (int64_t)D * D * (D + 2), nw[6] = {C * 27, C * C * 27, C * C * 27, C * C * 27, 6 * C, V};
    const int64_t no = 4 * C * V + 3 * (C * V / 8);
    float *w[6], *o[2] = {calloc((size_t)no, sizeof(float)), calloc((size_t)no, sizeof(float))};
    uint64_t h = 17;
    for (int t = 0; t < 6; t++) {
        w[t] = malloc(sizeof(float) * (size_t)nw[t]);
        const double sc = t == 5 ? 2 : t == 4 ? 0.5 : 1 / sqrt(27.0 * (t ? (double)C : 1));
        for (int64_t i = 0; i < nw[t]; i++) h = nwc_hash(h, (uint64_t)i), w[t][i] = (float)(((double)(h >> 11) * 0x1p-53 - 0.5) * sc + (t == 4 && (i / C) % 2 == 0 ? 1 : 0));
    }
    setenv("NWC_ACT", act, 1), setenv("NWC_GEMM", "bf16", 1), setenv("NWC_VNORM", "1", 1);
    int64_t nk[2], nkc[2];
    for (int r = 0; r < 2; r++) {
        if (r) setenv("NWC_NO_QABS", "1", 1), setenv("NWC_QST_SMALL", "0", 1), setenv("NWC_VNORM", "0", 1), setenv("NWC_NO_QCAT", "1", 1);   /* (and the input's 4-channel blocks a tile of 32 positions) */
        qa_net(D, w, o[r], &nk[r], 0);
        qa_net(D, w, o[r] + 3 * C * V + 2 * (C * V / 8), &nkc[r], 1);
    }
    unsetenv("NWC_NO_QABS"), unsetenv("NWC_QST_SMALL"), unsetenv("NWC_VNORM"), unsetenv("NWC_NO_QCAT"), unsetenv("NWC_ACT"), unsetenv("NWC_GEMM");
    nwc_set_backend(BK_CPU);
    int64_t nd = 0;
    double ma = 0;
    for (int64_t i = 0; i < no; i++) nd += memcmp(&o[0][i], &o[1][i], sizeof(float)) != 0, ma = fmax(ma, fabs(o[0][i]));
    printf("  NWC_ACT=%s (the concat net: %lld kernels, %lld)\n", act, (long long)nkc[0], (long long)nkc[1]);
    printf("  absorbed %lld kernels, the map kernels %lld: %lld of %lld values differ (largest %.3g)%s\n", (long long)nk[0], (long long)nk[1], (long long)nd,
           (long long)no, ma, nd || nk[0] >= nk[1] || !(ma > 0.1) ? " FAIL" : "");
    for (int t = 0; t < 6; t++) free(w[t]);
    free(o[0]), free(o[1]);
    fflush(stdout);
    return nd != 0 || nk[0] >= nk[1] || !(ma > 0.1);
}
/* (NWC_ACT=mx4 too: the input's 4-channel blocks e2m1, qst_small's two bytes of codes a block - NWC_QST_SMALL4) */
static int test_qst_absorb(void)
{
    if (!have_gpu()) return NWC_SKIP;
    return qst_absorb1("fp8") | qst_absorb1("mx4");
}
NWC_TEST_F(qst_absorb, NWC_T_PLAIN);   /* (it sets NWC_ACT / NWC_GEMM itself) */

/* a ViT MLP in inference at "* 8.8.8" (lower.c gemm_mx_store): fc1's paired SwiGLU epilogue stores its product MX e4m3 and fc2
   reads the codes as they lie (emit.c gemm_mxst, gemm_qd), not bf16 rounded again by fc2's pre-pass: the same bits as
   NWC_GEMM_MXST=0. 300 rows (a partial tile), hidden 96 (a tile's last block of 32 past it) */
static void mxst_run(float *o, int64_t M, int64_t K, int64_t N, int *nst)
{
    nt X = nt_param("x", 2, (int64_t[]){M, K}), W1 = nt_param("w1", 2, (int64_t[]){2 * N, K}), B1 = nt_param("b1", 1, (int64_t[]){2 * N});
    nt W2 = nt_param("w2", 2, (int64_t[]){K, N}), B2 = nt_param("b2", 1, (int64_t[]){K});
    nt_init_uniform(X, -1, 1, 1), nt_init_uniform(W1, -0.2, 0.2, 2), nt_init_uniform(W2, -0.2, 0.2, 3), nt_init_uniform(B1, -0.1, 0.1, 4), nt_init_uniform(B2, -0.1, 0.1, 5);
    nt_step_begin();
    nt h = nt_add(nt_matmul(X, nt_transpose(W1, 0, 1)), B1);
    nt a = nt_mul(nt_silu(nt_slice(h, (int64_t[]){0, 0}, (int64_t[]){M, N})), nt_slice(h, (int64_t[]){0, N}, (int64_t[]){M, 2 * N}));
    nt_out(nt_add(nt_matmul(a, nt_transpose(W2, 0, 1)), B2), o);
    nt_step_end();
    *nst = nwc_gemm_mxst_last;
    nt_free_all();
}
static int test_gemm_mxst(void)
{
    if (!have_gpu() || !nwc_gpu_has(GPU_MXMMA)) return printf("  no block-scaled mma\n"), NWC_SKIP;
    enum { M = 300, K = 64, N = 96 };
    static float o[2][M * K];
    char sf[] = "/tmp/nwc-mxst-XXXXXX";
    const int fd = mkstemp(sf);
    if (fd < 0 || write(fd, "* 8.8.8\n", 8) != 8) return printf("  FAIL: temp file\n"), 1;
    close(fd);
    nwc_set_backend(BK_GPU);
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_PREC", "auto", 1), setenv("NWC_PREC_SET", sf, 1);
    int ns[2];
    for (int r = 0; r < 2; r++) {
        if (r) setenv("NWC_GEMM_MXST", "0", 1);
        nwc_jit_reset();
        mxst_run(o[r], M, K, N, &ns[r]);
    }
    nwc_jit_reset();
    unlink(sf);
    unsetenv("NWC_GEMM_MXST"), unsetenv("NWC_GEMM"), unsetenv("NWC_PREC_SET"), setenv("NWC_PREC", "f32", 1);
    nwc_set_backend(BK_CPU);
    int64_t nd = 0;
    double ma = 0;
    for (int i = 0; i < M * K; i++) nd += memcmp(&o[0][i], &o[1][i], sizeof(float)) != 0, ma = fmax(ma, fabs(o[0][i]));
    const int bad = nd || ns[0] != 1 || ns[1] != 0 || !(ma > 0.01);
    printf("  stored mx8 %d (off: %d); %lld of %d values differ (largest %.3g)%s\n", ns[0], ns[1], (long long)nd, M * K, ma, bad ? " FAIL" : "");
    return bad;
}
NWC_TEST_F(gemm_mxst, NWC_T_HW | NWC_T_PLAIN);   /* (sm_120a: the block-scaled mma; it sets NWC_PREC_SET itself) */

/* GroupNorm's statistics fused into the conv's epilogue (exact sums: lower.c find_stats; NWC_GNFUSE_MX=1, not the block-scaled conv's
   default) against computed after it (NWC_NO_GNFUSE=1):
   a training step of two convs with GroupNorm + SiLU; the output and the weight gradients, the largest difference relative to the
   largest value */
extern _Atomic int nwc_wgq_vexpr_n;
static int gn_unfused_case(const char *line, int vec)   /* (vec: instead, the wgq prep's vector staging of these expressions against its scalar loads, bit for bit) */
{
    const int n0 = nwc_wgq_vexpr_n;
    int nv = 0;
    const int64_t xs[5] = {1, 32, 6, 7, 40}, ws[5] = {32, 32, 3, 3, 3};
    const int64_t nx = 32 * 6 * 7 * 40, nw = 32 * 32 * 27;
    float *x = malloc(sizeof(float) * (size_t)nx), *u = malloc(sizeof(float) * (size_t)nx), *o[2][3];
    uint64_t h = 13;
    for (int64_t i = 0; i < nx; i++) h = nwc_hash(h, (uint64_t)i), x[i] = (float)((double)(h >> 11) * 0x1p-53 - 0.5), u[i] = (float)((double)(h & 0xffff) / 65536.0 - 0.5);
    char sf[] = "/tmp/nwc-gnu-XXXXXX";
    const int fd = mkstemp(sf);
    if (fd < 0 || write(fd, line, strlen(line)) != (ssize_t)strlen(line)) return printf("  FAIL: temp file\n"), 1;
    close(fd);
    for (int m = 0; m < 2; m++) {
        setenv("NWC_GEMM", "bf16", 1), setenv("NWC_PREC", "auto", 1), setenv("NWC_PREC_SET", sf, 1), setenv("NWC_CONV_FP8", "1", 1);
        if (vec) setenv("NWC_ACT_SR", "1", 1);
        if (vec && m) setenv("NWC_WGQ_VEC", "1", 1);
        if (vec) setenv("NWC_NO_GNFUSE", "1", 1);
        else if (m) setenv("NWC_NO_GNFUSE", "1", 1);
        else setenv("NWC_GNFUSE_MX", "1", 1);   /* (fused: not the default for a block-scaled conv) */
        nwc_jit_reset();
        nwc_set_backend(BK_GPU);
        nt W0 = nt_param("w0", 5, ws), W1 = nt_param("w1", 5, ws);
        nt_init_uniform(W0, -0.1, 0.1, 3), nt_init_uniform(W1, -0.1, 0.1, 4);
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, xs, x), U = nt_input(NT_F32, 5, xs, u), g[2];
        nt hh = nt_silu(nt_group_norm(nt_conv(X, W0, nullptr, (int[]){1, 1, 1}, nullptr, 1), 8, nullptr, nullptr, 1e-5));
        nt z = nt_silu(nt_group_norm(nt_conv(hh, W1, nullptr, (int[]){1, 1, 1}, nullptr, 1), 8, nullptr, nullptr, 1e-5));
        nt_grad(nt_sum_all(nt_mul(z, U)), 2, (nt[]){W0, W1}, g);
        for (int j = 0; j < 2; j++) o[m][j] = malloc(sizeof(float) * (size_t)nw), nt_out(g[j], o[m][j]);
        o[m][2] = malloc(sizeof(float) * (size_t)nx), nt_out(z, o[m][2]);
        nt_step_end();
        nt_free_all();
        unsetenv("NWC_GEMM"), unsetenv("NWC_PREC_SET"), setenv("NWC_PREC", "f32", 1), unsetenv("NWC_CONV_FP8"), unsetenv("NWC_NO_GNFUSE"), unsetenv("NWC_GNFUSE_MX");
        unsetenv("NWC_WGQ_VEC"), unsetenv("NWC_ACT_SR");
        if (!m) nv = nwc_wgq_vexpr_n - n0;
    }
    if (vec) printf("  %d operands staged by vectors\n", nv);
    unlink(sf);
    nwc_jit_reset();
    nwc_set_backend(BK_CPU);
    int bad = 0;
    for (int j = 0; j < 3; j++) {
        const int64_t n = j < 2 ? nw : nx;
        double mx = 0, e = 0;
        int64_t nd = 0;
        for (int64_t i = 0; i < n; i++) {
            mx = fmax(mx, fabs(o[0][j][i])), e = fmax(e, fabs((double)o[0][j][i] - o[1][j][i]));
            nd += memcmp(&o[0][j][i], &o[1][j][i], sizeof(float)) != 0;
        }
        const int ok = vec ? !nd && nv > 0 : e <= 2e-2 * mx;
        printf("  %c %s: %lld of %lld differ, max %.2e of %.2e%s\n", line[2], j == 2 ? "output" : j ? "grad w1" : "grad w0", (long long)nd, (long long)n, e, mx, ok ? "" : " FAIL");
        bad |= !ok;
    }
    for (int m = 0; m < 2; m++) free(o[m][0]), free(o[m][1]), free(o[m][2]);
    free(x), free(u);
    return bad;
}
static int test_gn_unfused(void)
{
    if (!have_gpu() || !nwc_gpu_has(GPU_MXMMA)) {
        printf("  skipped: no GPU with the block-scaled mma\n");
        return NWC_SKIP;
    }
    return gn_unfused_case("* 88888\n", 0) | gn_unfused_case("* 44444\n", 0);
}
NWC_TEST_F(gn_unfused, NWC_T_HW | NWC_T_PLAIN);
static int test_wgq_vexpr(void)
{
    if (!have_gpu() || !nwc_gpu_has(GPU_MXMMA)) {
        printf("  skipped: no GPU with the block-scaled mma\n");
        return NWC_SKIP;
    }
    return gn_unfused_case("* 88888\n", 1) | gn_unfused_case("* 44444\n", 1);
}
NWC_TEST_F(wgq_vexpr, NWC_T_QUICK | NWC_T_HW | NWC_T_PLAIN);

/* a staged rounding (lower.c L.sq: each block-scaled conv's staging rounds its input expression, GroupNorm + SiLU of a stored
   conv output) against stored once by a QST kernel (NWC_SQ=0): the same bits; e4m3 (NWC_ACT=fp8) and e2m1 widened onto the e4m3
   mma (NWC_ACT=mx4 NWC_MXF4=0: the "mx4q" kind of mega2's student job, x6-8 its floor staged; stored once by default, NWC_SQ_W4=1
   staged) and on e2m1 weights (kind::mxf4; stored once by default, NWC_SQ_F4=1 staged) */
static int sq_case(const char *act, int f4w)
{
    const int64_t xs[5] = {1, 64, 8, 9, 40}, w0s[5] = {64, 64, 3, 3, 3}, w1s[5] = {32, 64, 3, 3, 3};
    const int64_t nx = 64 * 8 * 9 * 40, ny = 32 * 8 * 9 * 40;
    float *x = malloc(sizeof(float) * (size_t)nx), *o[2];
    uint64_t h = 17;
    for (int64_t i = 0; i < nx; i++) h = nwc_hash(h, (uint64_t)i), x[i] = (float)((double)(h >> 11) * 0x1p-53 - 0.5);
    char kl[] = "/tmp/nwc-sqk-XXXXXX";
    const int kfd = mkstemp(kl);
    if (kfd < 0) return printf("  FAIL: temp file\n"), 1;
    close(kfd);
    for (int m = 0; m < 2; m++) {
        setenv("NWC_GEMM", "bf16", 1), setenv("NWC_ACT", act, 1);
        if (f4w) setenv("NWC_MXF4", "0", 1);
        if (m) setenv("NWC_SQ", "0", 1);
        else setenv("NWC_KLIST", kl, 1), setenv("NWC_SQ_W4", "1", 1), setenv("NWC_SQ_F4", "1", 1);   /* (staged: e2m1 is stored once by default) */
        nwc_jit_reset();
        nwc_set_backend(BK_GPU);
        nt W0 = nt_param("w0", 5, w0s), W1 = nt_param("w1", 5, w1s);
        nt_init_uniform(W0, -0.05, 0.05, 3), nt_init_uniform(W1, -0.05, 0.05, 4);
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, xs, x);
        nt hh = nt_silu(nt_group_norm(nt_conv(X, W0, nullptr, (int[]){1, 1, 1}, nullptr, 1), 8, nullptr, nullptr, 1e-5));
        nt z = nt_conv(hh, W1, nullptr, (int[]){1, 1, 1}, nullptr, 1);
        o[m] = malloc(sizeof(float) * (size_t)ny), nt_out(z, o[m]);
        nt_step_end();
        nt_free_all();
        unsetenv("NWC_GEMM"), unsetenv("NWC_ACT"), unsetenv("NWC_MXF4"), unsetenv("NWC_SQ"), unsetenv("NWC_KLIST"), unsetenv("NWC_SQ_W4"), unsetenv("NWC_SQ_F4");
    }
    nwc_jit_reset();
    nwc_set_backend(BK_CPU);
    FILE *kf = fopen(kl, "r");
    char ln[512];
    int nq = 0;
    while (kf && fgets(ln, sizeof ln, kf)) nq += strstr(ln, "dconv mx") && strstr(ln, "q ") != nullptr;
    if (kf) fclose(kf);
    unlink(kl);
    int64_t nd = 0;
    for (int64_t i = 0; i < ny; i++) nd += memcmp(&o[0][i], &o[1][i], sizeof(float)) != 0;
    printf("  %s%s: staged convs %d, outputs differing from stored once: %lld of %lld%s\n", act, f4w ? " (e4m3 mma)" : "", nq, (long long)nd, (long long)ny,
           nq && !nd ? "" : " FAIL");
    free(o[0]), free(o[1]), free(x);
    return !nq || nd;
}
static int test_sq_stored(void)
{
    if (!have_gpu() || !nwc_gpu_has(GPU_MXMMA)) {
        printf("  skipped: no GPU with the block-scaled mma\n");
        return NWC_SKIP;
    }
    return sq_case("fp8", 0) | sq_case("mx4", 1) | sq_case("mx4", 0);
}
NWC_TEST_F(sq_stored, NWC_T_HW | NWC_T_PLAIN);
/* emit.c chop (a 1x1 conv's [Co][Ci] weight gradient as a thread a tile of outputs, a position's factors made once) against the
   lane-an-output body (NWC_CHOP=0) and a double reference: f32, then NWC_ACT=mx4 (the factors' decode in the tile) */
extern int nwc_chop_n;
static int test_chop(void)
{
    if (!have_gpu()) return printf("  no GPU\n"), NWC_SKIP;
    enum { C = 16, D = 16, H = 20, W = 24 };
    const int64_t xs[5] = {1, C, D, H, W}, ws[5] = {C, C, 1, 1, 1}, S = (int64_t)D * H * W, nx = C * S, nw = C * C;
    float *x = malloc(sizeof(float) * (size_t)nx), *u = malloc(sizeof(float) * (size_t)nx), *o[2][2];
    uint64_t h = 7;
    for (int64_t i = 0; i < nx; i++) h = nwc_hash(h, (uint64_t)i), x[i] = (float)((double)(h >> 11) * 0x1p-53 - 0.5), u[i] = (float)((double)(h & 0xffff) / 65536.0 - 0.5);
    int bad = 0;
    for (int f = 0; f < 2; f++) {
        int nch = 0;
        for (int m = 0; m < 2; m++) {
            setenv("NWC_CHOP", m ? "1" : "0", 1), setenv("NWC_TINY_GEMM", "0", 1);   /* (the reduction, not the GEMM: lower.c wg_tiny) */
            if (f) setenv("NWC_ACT", "mx4", 1), setenv("NWC_GEMM", "bf16", 1), setenv("NWC_PREC", "auto", 1);
            nwc_jit_reset();
            nwc_set_backend(BK_GPU);
            const int n0 = nwc_chop_n;
            nt W0 = nt_param("w0", 5, ws);
            nt_init_uniform(W0, -0.1, 0.1, 3);
            nt_step_begin();
            nt X = nt_input(NT_F32, 5, xs, x), U = nt_input(NT_F32, 5, xs, u), g[2];
            nt z = nt_silu(nt_conv(nt_silu(X), W0, nullptr, (int[]){0, 0, 0}, nullptr, 1));
            nt_grad(nt_sum_all(nt_mul(z, U)), 2, (nt[]){W0, X}, g);
            o[m][0] = malloc(sizeof(float) * (size_t)nw), nt_out(g[0], o[m][0]);
            o[m][1] = malloc(sizeof(float) * (size_t)nx), nt_out(g[1], o[m][1]);
            nt_step_end();
            nt_free_all();
            if (m) nch = nwc_chop_n - n0;
            unsetenv("NWC_CHOP"), unsetenv("NWC_TINY_GEMM"), unsetenv("NWC_ACT"), unsetenv("NWC_GEMM"), setenv("NWC_PREC", "f32", 1);
        }
        double md = 0, mx = 0;
        for (int64_t i = 0; i < nw; i++) {
            const double d = fabs((double)o[0][0][i] - o[1][0][i]);
            md = d > md ? d : md, mx = fabs(o[0][0][i]) > mx ? fabs(o[0][0][i]) : mx;
        }
        int64_t nxd = 0;
        for (int64_t i = 0; i < nx; i++) nxd += memcmp(&o[0][1][i], &o[1][1][i], sizeof(float)) != 0;
        const int fail = !(md <= 1e-5 * (mx > 1 ? mx : 1)) || nxd || nch < 1;
        printf("  %s: chop kernels %d, weight gradient max |chop - lane| %.3g of max %.3g, data gradient values differing %lld%s\n", f ? "mx4" : "f32", nch, md, mx,
               (long long)nxd, fail ? " FAIL" : "");
        bad += fail;
        for (int m = 0; m < 2; m++) free(o[m][0]), free(o[m][1]);
    }
    nwc_jit_reset();
    nwc_set_backend(BK_CPU);
    free(x), free(u);
    return bad != 0;
}
NWC_TEST_F(chop, NWC_T_QUICK | NWC_T_PLAIN);
