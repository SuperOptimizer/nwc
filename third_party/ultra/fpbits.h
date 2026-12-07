#pragma once
/* The bit tests of src/fp.h as plain inline functions, valid C and C++: for device code (.cu, opt_k.h), which cannot take
   fp.h's _Generic names. Host C code includes fp.h. The rule is the same on the device as on the host (NETSPEC 3): a
   non-finite value is found by the exponent field of its representation, never by a comparison, which fast-math may decide
   without looking. */
#include <stdint.h>
#include <string.h>

static inline uint32_t fp_bits32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline uint64_t fp_bits64(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static inline float fp_from32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline double fp_from64(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }

static inline int fp_nan32(float f) { return (fp_bits32(f) & 0x7fffffffu) > 0x7f800000u; }
static inline int fp_nan64(double d) { return (fp_bits64(d) & 0x7fffffffffffffffull) > 0x7ff0000000000000ull; }
static inline int fp_inf32(float f) { return (fp_bits32(f) & 0x7fffffffu) == 0x7f800000u; }
static inline int fp_inf64(double d) { return (fp_bits64(d) & 0x7fffffffffffffffull) == 0x7ff0000000000000ull; }
static inline int fp_fin32(float f) { return (fp_bits32(f) & 0x7f800000u) != 0x7f800000u; }
static inline int fp_fin64(double d) { return (fp_bits64(d) & 0x7ff0000000000000ull) != 0x7ff0000000000000ull; }
static inline int fp_sign32(float f) { return (int)(fp_bits32(f) >> 31); }
static inline int fp_sign64(double d) { return (int)(fp_bits64(d) >> 63); }

/* 0 < x <= DBL_MAX: a positive finite number; not NaN, not an infinity, not zero, nothing negative */
static inline int fp_pos64(double d) { return fp_bits64(d) - 1ull < 0x7fefffffffffffffull; }
static inline int fp_pos32(float f) { return fp_bits32(f) - 1u < 0x7f7fffffu; }

/* |x| with the sign bit set when neg: -0 included, which -x under fast-math may not give */
static inline float fp_setsign32(float x, int neg) { return fp_from32((fp_bits32(x) & 0x7fffffffu) | (neg ? 0x80000000u : 0u)); }
static inline double fp_setsign64(double x, int neg) { return fp_from64((fp_bits64(x) & 0x7fffffffffffffffull) | (neg ? 1ull << 63 : 0ull)); }

/* Are all n numbers finite? The scan over a gradient before every step. The exponent fields are read as integers from memory
   and folded into one word (field + 1 carries into the next bit only for the all-ones field of an infinity or a NaN), which the
   compiler vectorises: 0.04 ns per float and 0.09 per double, where a loop over fp_isfinite takes 0.65 and a comparison loop
   0.13 to 0.9 (measured, -O3 -march=native). */
static inline int fp_all_finite32(const float *p, size_t n)
{
    uint32_t bad = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, p + i, 4);
        bad |= (u >> 23 & 0xffu) + 1u;
    }
    return !(bad & 0x100u);
}
static inline int fp_all_finite64(const double *p, size_t n)
{
    uint64_t bad = 0;
    for (size_t i = 0; i < n; i++) {
        uint64_t u;
        memcpy(&u, p + i, 8);
        bad |= (u >> 52 & 0x7ffu) + 1u;
    }
    return !(bad & 0x800u);
}
