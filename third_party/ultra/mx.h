#pragma once
/* Host MX formats, bit for bit with the device (ports of ~/ufsm/src/lp_common.cuh 487-614 and mx_sw.cuh at 23c6f743).
   e2m1 nibble: bit 3 sign, bits 0-2 index into {0, .5, 1, 1.5, 2, 3, 4, 6}. ue8m0 scale byte s: 2^(s - 127), 0xFF non-finite. */
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include "fp.h"

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

static inline uint32_t sr_hash(uint32_t seed, uint64_t id)
{
    uint32_t h = seed ^ (uint32_t)id * 0x9e3779b1u ^ (uint32_t)(id >> 32) * 0x85ebca77u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return h;
}
/* eight 16-bit uniforms per key: value j of a word uses (hh[j >> 1] >> 16 (j & 1)) & 0xffff */
static inline void sr_hash4(uint32_t seed, uint64_t key, uint32_t *hh)
{
    hh[0] = sr_hash(seed, key);
    for (int i = 1; i < 4; i++) {
        uint32_t h = (hh[i - 1] ^ (hh[i - 1] >> 15)) * 0x2c1b3c6du;
        h ^= h >> 12; h *= 0x297a2d39u; hh[i] = h ^ (h >> 15);
    }
}
/* the SR seed of one tensor; never 0, so the device may keep 0 for "round to nearest" */
static inline uint32_t mx_seed(uint32_t run, uint64_t step, int layer, int role)
{
    return sr_hash(sr_hash(run, step), (uint64_t)layer << 8 | (uint64_t)role) | 1u;
}

/* = cvt.rn.satfinite.e2m1x2.f32: ties to even code, |x| > 5 (incl. inf) -> 6, NaN -> +6 */
static inline unsigned e2m1_rn(float x)
{
    const uint32_t u = f2u(x), s = (u >> 28) & 8u, a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return 7u;
    if (a > 0x40a00000u) return s | 7u;
    if (a >= 0x3f800000u) return s | (((a + 0x1fffffu + ((a >> 22) & 1u)) >> 22) - 252u);
    if (a <= 0x3e800000u) return s;
    if (a < 0x3f400000u) return s | 1u;
    return s | 2u;
}
/* exact stochastic rounding (sr_e2m1_nib): floor(t(|x|) + u16 / 65536) with t piecewise linear through the codes; GPU
   conversion semantics for the non-finite inputs of a 0xFF block (NaN -> 0, the device's canonical NaN is positive) */
static inline unsigned e2m1_sr(float x, unsigned u16)
{
    if (fp_isnan(x)) return 0u;   /* by its bits: (unsigned)NaN is undefined, and what the conversion instruction gives would spill into the next nibble */
    const float a = fabsf(x), m = a + a < a + 2.f ? a + a : a + 2.f, h = a * 0.5f + 4.f;   /* a / 2 is exact: one rounding, as fmaf */
    const float t = m < h ? m : h;
    const float u = u2f(0x3f800000u | (u16 << 7)) - 1.f, s = t + u;
    return (s >= 7.f ? 7u : (unsigned)s) | (f2u(x) >> 28 & 8u);
}
static inline float e2m1_dec(unsigned n)
{
    static const float g[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return u2f(f2u(g[n & 7u]) | (n & 8u) << 28);   /* the sign by its bit: code 8 is -0 */
}
/* scale exponent: ceil(log2(amax * inv_qmax)) in [-126, 126]; 128 (byte 0xFF) for a non-finite amax */
static inline int mx_exp(float amax, float inv_qmax)
{
    const uint32_t u = f2u(amax * inv_qmax);
    if ((u & 0x7fffffffu) >= 0x7f800000u) return 128;
    const int e = (int)((u >> 23) & 0xff) - 127 + ((u & 0x7fffff) != 0);
    return e < -126 ? -126 : e > 126 ? 126 : e;
}
static inline float exp2i(int e) { return u2f((uint32_t)(127 + e) << 23); }   /* e = -128 -> -inf, 128 -> inf, as the device */
static inline float mx_scale(unsigned s) { return u2f(s << 23); }
/* NaN-propagating amax over the magnitude bits; inputs flushed to zero below FLT_MIN (device fast-math FTZ) */
static inline float mx_amax(float *v, int n)
{
    uint32_t a = 0;
    for (int i = 0; i < n; i++) {
        uint32_t b = f2u(v[i]) & 0x7fffffffu;
        if (b < 0x00800000u) v[i] = u2f(f2u(v[i]) & 0x80000000u), b = 0;   /* |v| < FLT_MIN, on the bits: a NaN is never taken for small */
        a = b > a ? b : a;
    }
    return u2f(a);
}

/* one 32-value block -> 16 bytes (value c in nibble c & 1 of byte c >> 1) + returned scale byte.
   seed 0: RN; otherwise exact SR, word w (values 8w..8w+7) keyed by key + w * kstep. v is flushed in place. */
static inline unsigned mx4_enc(float *v, uint32_t seed, uint64_t key, uint64_t kstep, uint8_t *q)
{
    const int e = mx_exp(mx_amax(v, 32), 1.f / 6.f);
    const float m = exp2i(-e);
    memset(q, 0, 16);
    for (int w = 0; w < 4; w++) {
        uint32_t hh[4];
        if (seed) sr_hash4(seed, key + (uint64_t)w * kstep, hh);
        for (int j = 0; j < 8; j++) {
            const int c = 8 * w + j;
            const unsigned n = seed ? e2m1_sr(v[c] * m, (hh[j >> 1] >> (16 * (j & 1))) & 0xffffu) : e2m1_rn(v[c] * m);
            q[c >> 1] |= (uint8_t)(n << (4 * (c & 1)));
        }
    }
    return (unsigned)(e + 127);
}
static inline void mx4_dec(const uint8_t *q, unsigned s, float *v)
{
    const float sc = mx_scale(s);
    for (int c = 0; c < 32; c++) v[c] = e2m1_dec(q[c >> 1] >> (4 * (c & 1)) & 15u) * sc;
}
/* quantise-dequantise of a 32-value block in place */
static inline void mx4_qdq(float *v, uint32_t seed, uint64_t key, uint64_t kstep)
{
    uint8_t q[16];
    mx4_dec(q, mx4_enc(v, seed, key, kstep, q), v);
}
