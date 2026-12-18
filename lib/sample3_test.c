/* nt_sample3 against a double loop nest of augmentations' aug_lattice_box (lattice interpolated with aligned corners, then the
   volume sampled; corners outside take fill): u8 and f32 volumes, linear and nearest, a lattice reaching past every face */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "jit.h"
#include "nt_sample3.h"

enum { D = 13, H = 11, W = 17, K0 = 3, K1 = 4, K2 = 5, O0 = 9, O1 = 10, O2 = 12, NO = O0 * O1 * O2 };
static double rv(const float *v, int64_t i0, int64_t i1, int64_t i2, double fill)
{
    return i0 < 0 || i0 >= D || i1 < 0 || i1 >= H || i2 < 0 || i2 >= W ? fill : v[(i0 * H + i1) * W + i2];
}
static void ref(const float *v, const float *lat, int mode, double fill, double *out, double *mask)
{
    const int64_t nk[3] = {K0, K1, K2}, od[3] = {O0, O1, O2};
    for (int64_t z = 0; z < O0; z++)
        for (int64_t y = 0; y < O1; y++)
            for (int64_t x = 0; x < O2; x++) {
                const int64_t u[3] = {z, y, x};
                int64_t k[3];
                double t[3], p[3];
                for (int d = 0; d < 3; d++) {
                    const double g = (double)u[d] * (double)(nk[d] - 1) / (double)(od[d] - 1);
                    k[d] = (int64_t)floor(g);
                    if (k[d] > nk[d] - 2) k[d] = nk[d] - 2;
                    t[d] = g - (double)k[d];
                }
                for (int a = 0; a < 3; a++) {
                    double s = 0;
                    for (int c = 0; c < 8; c++) {
                        const int c0 = c >> 2, c1 = c >> 1 & 1, c2 = c & 1;
                        const double w = (c0 ? t[0] : 1 - t[0]) * (c1 ? t[1] : 1 - t[1]) * (c2 ? t[2] : 1 - t[2]);
                        s += w * lat[((a * K0 + k[0] + c0) * K1 + k[1] + c1) * K2 + k[2] + c2];
                    }
                    p[a] = s;
                }
                const int64_t o = (z * O1 + y) * O2 + x, n0 = (int64_t)floor(p[0] + .5), n1 = (int64_t)floor(p[1] + .5), n2 = (int64_t)floor(p[2] + .5);
                mask[o] = n0 >= 0 && n0 < D && n1 >= 0 && n1 < H && n2 >= 0 && n2 < W;
                if (mode == NT_S3_NEAREST) {
                    out[o] = rv(v, n0, n1, n2, fill);
                    continue;
                }
                const int64_t f0 = (int64_t)floor(p[0]), f1 = (int64_t)floor(p[1]), f2 = (int64_t)floor(p[2]);
                const double a0 = p[0] - f0, a1 = p[1] - f1, a2 = p[2] - f2;
                double s = 0;
                for (int c = 0; c < 8; c++) {
                    const int c0 = c >> 2, c1 = c >> 1 & 1, c2 = c & 1;
                    s += (c0 ? a0 : 1 - a0) * (c1 ? a1 : 1 - a1) * (c2 ? a2 : 1 - a2) * rv(v, f0 + c0, f1 + c1, f2 + c2, fill);
                }
                out[o] = s;
            }
}
static int test_sample3(void)
{
    static float v[D * H * W], lat[3 * K0 * K1 * K2], out[NO], msk[NO];
    static uint8_t v8[D * H * W];
    static double ro[NO], rm[NO];
    for (int i = 0; i < D * H * W; i++) v8[i] = (uint8_t)((i * 37 + (i * i) % 101) & 255), v[i] = v8[i];
    const int n[3] = {D, H, W};
    for (int a = 0; a < 3; a++)   /* (a rotated, scaled box with a wobble: beyond each face by up to 2.5 voxels) */
        for (int i = 0; i < K0 * K1 * K2; i++) {
            const int k0 = i / (K1 * K2), k1 = i / K2 % K1, k2 = i % K2, kk[3] = {k0, k1, k2}, nk[3] = {K0, K1, K2};
            const double s = (double)kk[a] / (nk[a] - 1), o = (double)kk[(a + 1) % 3] / (nk[(a + 1) % 3] - 1);
            lat[a * K0 * K1 * K2 + i] = (float)(-2.5 + (n[a] + 4) * (0.85 * s + 0.15 * o) + 0.37 * sin(1.3 * i + a));
        }
    const int64_t od[3] = {O0, O1, O2};
    int bad = 0;
    for (int c = 0; c < 4; c++) {
        const int mode = c & 1, u8 = c >> 1;
        const double fill = c == 3 ? 7 : 0;
        nt_step_begin();
        nt V = u8 ? nt_input(NT_U8, 3, (int64_t[]){D, H, W}, v8) : nt_input(NT_F32, 3, (int64_t[]){D, H, W}, v);
        nt L = nt_input(NT_F32, 4, (int64_t[]){3, K0, K1, K2}, lat), M;
        nt_out(nt_sample3(V, L, od, mode, fill, &M), out), nt_out(M, msk);
        nt_step_end();
        nt_free_all();
        ref(v, lat, mode, fill, ro, rm);
        double e = 0;
        int mm = 0, nin = 0, nb = 0;
        for (int i = 0; i < NO; i++) e = fmax(e, fabs(out[i] - ro[i])), mm += msk[i] != rm[i], nin += rm[i] > 0;
        if (mode == NT_S3_NEAREST)   /* (a tie at a half voxel may round either way in f32: count the misses) */
            for (int i = 0; i < NO; i++) nb += fabs(out[i] - ro[i]) > 1e-3;
        printf("  %s %s fill %g: max |err| %.2e, nearest misses %d, mask misses %d, %d of %d inside\n", u8 ? "u8 " : "f32", mode ? "nearest" : "linear ",
               fill, e, nb, mm, nin, NO);
        bad |= mode ? nb > 2 : !(e < 2e-3);
        bad |= mm > 2 || nin == NO || nin == 0;
    }
    return bad;
}
NWC_TEST_F(sample3, NWC_T_QUICK | NWC_T_PLAIN);

/* lower.c's bf16 stores (NWC_STORE_BF16) never round a coordinate: a lattice reaching x 300..330 of a 400-wide volume, linear,
   the gradient of the volume (a parameter: the floors and weights kept for the backward) on the GPU with every large temporary
   stored bf16, against the same without. bf16 holds 8 bits: a floor of 301 stored as 300 or 302 moves a voxel's gradient (an
   error of the order of the gradient); the weights' rounding alone stays near 1e-2 */
static int test_sample3_coord(void)
{
    nwc_set_backend(nwc_backend_default());
    if (nwc_backend() != BK_GPU) return NWC_SKIP;
    enum { XD = 2, XH = 3, XW = 400, Q0 = 2, Q1 = 3, Q2 = 61, NQ = Q0 * Q1 * Q2, NV = XD * XH * XW };
    static float v[NV], lat[3 * 2 * 2 * 2], r[NQ], gv[2][NV];
    for (int i = 0; i < NV; i++) v[i] = (float)(i % 7);
    for (int i = 0; i < NQ; i++) r[i] = (float)(1 + i % 5);
    for (int i = 0; i < 8; i++) {
        const int k0 = i >> 2, k1 = i >> 1 & 1, k2 = i & 1;
        lat[i] = (float)(0.3 * k0), lat[8 + i] = (float)(1.7 * k1), lat[16 + i] = (float)(300.37 + 30 * k2);
    }
    for (int c = 0; c < 2; c++) {
        if (c) setenv("NWC_STORE_BF16", "0.000001", 1);
        nt V = nt_param("s3v", 3, (int64_t[]){XD, XH, XW});
        nt_param_set(V, v);
        nt_step_begin();
        nt L = nt_input(NT_F32, 4, (int64_t[]){3, 2, 2, 2}, lat), R = nt_input(NT_F32, 3, (int64_t[]){Q0, Q1, Q2}, r), M, g;
        nt y = nt_sample3(V, L, (int64_t[]){Q0, Q1, Q2}, NT_S3_LINEAR, 0, &M);
        nt_grad(nt_sum_all(nt_mul(y, R)), 1, (nt[]){V}, &g);
        nt_out(g, gv[c]);
        nt_step_end();
        nt_free_all();
        unsetenv("NWC_STORE_BF16");
    }
    double e = 0, m = 0;
    for (int i = 0; i < NV; i++) e = fmax(e, fabs(gv[0][i] - gv[1][i])), m = fmax(m, fabs(gv[0][i]));
    printf("  linear x 300..330, the volume's gradient under NWC_STORE_BF16: max |diff| %.2e of max %.2e\n", e, m);
    return !(m > 0) || e > 2e-2 * m;
}
NWC_TEST_F(sample3_coord, NWC_T_QUICK | NWC_T_PLAIN);
