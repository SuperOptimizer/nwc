/* Low-precision activation storage (NWC_ACT), shared word for word by the reference (ref.c includes this file) and the
   generated kernels (emit.c embeds it after its prelude): the same float operations on both, so the reference emulates the
   kernels' quantisation bit for bit. Needs F, nwc_bits, nwc_float, nwc_hash, nwc_e2m1 (= ultra e2m1_rn) and nwc_e2m1_dec.
   A block is n <= 32 consecutive channels with one ue8m0 scale 2^e, e = ceil(log2(amax / qmax)) clamped to [-126, 126]
   (ultra mx.h, ufsm lp_common.cuh: qmax 448 for e4m3, 6 for e2m1); inputs below FLT_MIN are flushed to zero first. */

/* FI: the small codecs and loads, inlined at every use (the generated kernels define it __forceinline__: left to the compiler a
   kernel's load sites stayed calls, each with a 64-bit division by its block width; inlined that is a shift) */
#ifndef FI
#define FI F
#endif

/* = cvt.rn.satfinite.e4m3x2.f32 (ufsm mx_sw.cuh mxsw_enc_e4m3): nearest even, saturating to +-448, NaN -> 0x7f. The generated GPU
   code (NWC_HW_CODEC) runs the instructions themselves where the GPU has them (sm_89 on), branch free (the decode through f16,
   exact; NaN a NaN) */
#if defined(NWC_HW_CODEC) && __CUDA_ARCH__ >= 890
F unsigned nwc_enc_e4m3(float x) {
    uint32_t d;
    asm("{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %1, %2; cvt.u32.u16 %0, t; }" : "=r"(d) : "f"(0.0f), "f"(x));
    return d & 0xffu;
}
FI float nwc_dec_e4m3(unsigned b) {
    float r;
    asm("{ .reg .b16 t, l; .reg .b32 f; cvt.u16.u32 t, %1; cvt.rn.f16x2.e4m3x2 f, t; cvt.u16.u32 l, f; cvt.f32.f16 %0, l; }" : "=f"(r) : "r"(b & 0xffu));
    return r;
}
#else
F unsigned nwc_enc_e4m3(float x) {
    const uint32_t u = nwc_bits(x), s = (u >> 24) & 0x80u, a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return 0x7fu;
    if (a >= 0x43e00000u) return s | 0x7eu;
    if (a >= 0x3c800000u) return s | (((a + 0x7ffffu + ((a >> 20) & 1u)) >> 20) - (120u << 3));
    const int e = (int)(a >> 23);
    if (e < 116) return s;
    const uint32_t m = (a & 0x7fffffu) | 0x800000u;
    const int sh = 141 - e;
    const uint32_t q = m >> sh, rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
    return s | (q + (rem > half || (rem == half && (q & 1u))));
}
#if defined(NWC_HW_CODEC) && defined(__CUDA_ARCH__)
/* (sm_80 / sm_86: the code's bits as an f16's, exponent bias 15 against 7, so times 2^8: exact, subnormals too; branch free) */
FI float nwc_dec_e4m3(unsigned b) {
    float r;
    asm("{ .reg .b16 t; cvt.u16.u32 t, %1; cvt.f32.f16 %0, t; }" : "=f"(r) : "r"((b & 0x80u) << 8 | (b & 0x7fu) << 7));
    r *= 256.0f;
    return (b & 0x7fu) == 0x7fu ? nwc_float(0x7fc00000u | (b & 0x80u) << 24) : r;
}
#else
FI float nwc_dec_e4m3(unsigned b) {
    const uint32_t e = (b >> 3) & 15u, m = b & 7u, s = (b & 0x80u) << 24;
    if ((b & 0x7fu) == 0x7fu) return nwc_float(0x7fc00000u | s);
    if (e) return nwc_float(s | (e + 120u) << 23 | m << 20);
    return nwc_float(s | nwc_bits((float)m * 0x1p-9f));
}
#endif
#endif
/* the uniform of a stochastically rounded element: 24 bits of its hash, exact in float */
F float nwc_sr_u(uint64_t seed, uint64_t i) { return (float)(nwc_hash(seed, i) >> 40) * 0x1p-24f; }
/* the uniform of element c of a block (its index along the block's axis, elements is apart in the tensor from i0): four
   neighbours share the hash of the first one's flat index, 16 bits each - (k + 1/2) 2^-16, exact in float, so that a value is
   rounded up with its probability to 2^-17 of a step, without a bias of one sign, and one on the grid stays. A hash an element
   was most of a gradient store's arithmetic (splitmix64: two 64-bit products). c a constant at the use: one hash a four */
FI float nwc_sr_uc(uint64_t seed, uint64_t i0, uint64_t c, uint64_t is) {
    const uint64_t h = nwc_hash(seed, i0 + (c & ~(uint64_t)3) * is);
    return ((float)(int)((uint32_t)(h >> 16 * (c & 3)) & 0xffffu) + 0.5f) * 0x1p-16f;
}
/* a site's seed salted with the step (graph.c nwc_sr_seed): st the address of the step word the run uploads (jit.c sr_upload; 0
   in a frozen or tuned kernel: the seed as it is) */
F uint64_t nwc_srs(uint64_t seed, unsigned long long st) { const uint64_t s = st ? *(const uint64_t *)st : 0; return s ? nwc_hash(seed, s) | 1 : seed; }
/* y (already block-scaled: |y| <= qmax) on the e4m3 / e2m1 grid: nearest even, or (sr) down or up with probability the distance
   to the grid point below over the step: up when u < that fraction. Every operation exact. */
F float nwc_q_e4m3(float y, float u, int sr) {
    const uint32_t b = nwc_bits(y), a = b & 0x7fffffffu;
    if (!sr || a >= 0x7f800000u) return nwc_dec_e4m3(nwc_enc_e4m3(y));
    int e = (int)(a >> 23) - 127;
    if (e < -6) e = -6;
    const float q = nwc_float((uint32_t)(e - 3 + 127) << 23), r = nwc_float(a) * nwc_float((uint32_t)(127 - e + 3) << 23);
    const int fl = (int)r;
    float v = (float)(fl + (u < r - (float)fl)) * q;
    if (v > 448.f) v = 448.f;
    return nwc_float(nwc_bits(v) | (b & 0x80000000u));
}
F float nwc_q_e2m1(float y, float u, int sr) {
    const uint32_t b = nwc_bits(y), a = b & 0x7fffffffu;
    if (!sr || a > 0x40c00000u) return nwc_e2m1_dec(nwc_e2m1(y));
    const float x = nwc_float(a), q = x < 2.f ? .5f : x < 4.f ? 1.f : 2.f, r = x * (x < 2.f ? 2.f : x < 4.f ? 1.f : .5f);
    const int fl = (int)r;
    float v = (float)(fl + (u < r - (float)fl)) * q;
    if (v > 6.f) v = 6.f;
    return nwc_float(nwc_bits(v) | (b & 0x80000000u));
}
/* y (block-scaled for e4m3) on the e5m2 grid, nearest even: two mantissa bits (the e4m3 codes hold it exactly from 2^-7 up; the
   block-scaled GEMM's mixed choices, emit.c emit_cu_gemm_pre) */
F float nwc_q_e5m2(float y) {
    const uint32_t b = nwc_bits(y);
    if ((b & 0x7fffffffu) >= 0x7f800000u) return y;
    return nwc_float((b + 0x0fffffu + (b >> 21 & 1u)) & 0xffe00000u);
}
/* below FLT_MIN to (signed) zero, as the device's fast-math flushes */
#if defined(__CUDA_ARCH__)   /* (one instruction: x + -0 rounds to x itself, its zeros keep their sign, a subnormal is flushed on the way in) */
F float nwc_mx_ftz(float x) { float y; asm("add.rn.ftz.f32 %0, %1, 0f80000000;" : "=f"(y) : "f"(x)); return y; }
#else
F float nwc_mx_ftz(float x) { return (nwc_bits(x) & 0x7fffffffu) < 0x00800000u ? nwc_float(nwc_bits(x) & 0x80000000u) : x; }
#endif
/* the scale exponent of a block whose largest magnitude has the bits am */
F int nwc_mx_e(uint32_t am, int f4) {
    const uint32_t q = nwc_bits(nwc_float(am) * (f4 ? 1.f / 6.f : 1.f / 448.f));
    if ((q & 0x7fffffffu) >= 0x7f800000u) return 128;
    const int e = (int)((q >> 23) & 0xff) - 127 + ((q & 0x7fffff) != 0);
    return e < -126 ? -126 : e > 126 ? 126 : e;
}
/* a block of n values in place: each becomes its grid value (before the scale); returns the scale byte e + 127. f4: e2m1, else
   e4m3; seed nonzero: stochastic rounding, element i's uniform keyed by i0 and i (nwc_sr_uc; i0 + i is its flat index in the row-major tensor) */
F unsigned nwc_mxq(float *v, int n, int f4, uint64_t seed, uint64_t i0, uint64_t is) {
    uint32_t am = 0;
    for (int i = 0; i < n; i++) {
        v[i] = nwc_mx_ftz(v[i]);
        const uint32_t b = nwc_bits(v[i]) & 0x7fffffffu;
        am = b > am ? b : am;
    }
    const int e = nwc_mx_e(am, f4);
    const float m = nwc_float((uint32_t)(127 - e) << 23);
    for (int i = 0; i < n; i++) {
        const float y = v[i] * m, u = seed ? nwc_sr_uc(seed, i0, (uint64_t)i, is) : 0.f;
        v[i] = f4 ? nwc_q_e2m1(y, u, seed != 0) : nwc_q_e4m3(y, u, seed != 0);
    }
    return (unsigned)(e + 127);
}
FI float nwc_mx_scale(unsigned s) { return nwc_float(s << 23); }

/* storage (the kernels): a block of bw values at element p bw of a buffer whose scales start at byte so */
F void nwc_st8(const float *v, int bw, uint8_t *b, int64_t p, int64_t so, uint64_t seed, uint64_t i0, uint64_t is) {
    float w[32];
    for (int i = 0; i < bw; i++) w[i] = v[i];
    b[so + p] = (uint8_t)nwc_mxq(w, bw, 0, seed, i0, is);
    for (int i = 0; i < bw; i++) b[p * bw + i] = (uint8_t)nwc_enc_e4m3(w[i]);
}
F void nwc_st4(const float *v, int bw, uint8_t *b, int64_t p, int64_t so, uint64_t seed, uint64_t i0, uint64_t is) {
    float w[32];
    for (int i = 0; i < bw; i++) w[i] = v[i];
    b[so + p] = (uint8_t)nwc_mxq(w, bw, 1, seed, i0, is);
    for (int i = 0; i < bw; i += 2) b[(p * bw + i) >> 1] = (uint8_t)(nwc_e2m1(w[i]) | nwc_e2m1(w[i + 1]) << 4);
}
FI float nwc_ld8(const uint8_t *b, int64_t i, int64_t so, int bw) { return nwc_dec_e4m3(b[i]) * nwc_mx_scale(b[so + i / bw]); }
FI float nwc_ld4(const uint8_t *b, int64_t i, int64_t so, int bw) {
    return nwc_e2m1_dec((unsigned)(b[i >> 1] >> (4 * (i & 1))) & 15u) * nwc_mx_scale(b[so + i / bw]);
}
FI float nwc_ldbf(const uint16_t *b, int64_t i) { return nwc_float((uint32_t)b[i] << 16); }
F uint16_t nwc_stbf(float v) { return (uint16_t)(nwc_bits(nwc_bf16(v)) >> 16); }
