#pragma once
/* Floating point in host code (NETSPEC 3, "Floating point"). Every host file is compiled with full fast-math: sums may be
   reordered and vectorised, a * b + c may be one rounding, x / c may be x * (1 / c), and the optimiser may take every
   comparison for ordered (no NaN) and every value for finite. So:
     - a non-finite value is detected by its bits, with the helpers here, never by isnan / isfinite / isinf, x != x,
       x - x == 0 or a comparison written in the negative to catch NaN (!(a > b)). (The C library's own isnan, isinf and
       isfinite are true to the number under mcc at any options too - its headers and compiler see to that - which is what
       third-party code here relies on; ultra's own code says fp_ and does not depend on whose library it is built with.)
     - NaN may still be stored as "no value" (it is carried faithfully through assignments, arrays, files and printf),
       but only fp_isnan / fp_isfinite read it back, and nothing is computed from it;
     - a sign is read with fp_signbit and made with fp_setsign, never by negating a possible zero;
     - a result that must be one particular IEEE rounding (a published format, a byte the device also computes) is made
       with integer arithmetic on the bits, or in a function marked FP_STRICT, which the compiler builds without fast-math. */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "fpbits.h"   /* fp_bits32 / 64, fp_nan32 ..., fp_setsign32 / 64, fp_pos32 / 64, fp_all_finite32 / 64 */

#define fp_all_finite(p, n) _Generic((p), float *: fp_all_finite32, const float *: fp_all_finite32, default: fp_all_finite64)(p, n)

/* by the type of x (an integer argument is a double, as with the C library's macros) */
#define fp_isnan(x) _Generic((x), float: fp_nan32, default: fp_nan64)(x)
#define fp_isinf(x) _Generic((x), float: fp_inf32, default: fp_inf64)(x)
#define fp_isfinite(x) _Generic((x), float: fp_fin32, default: fp_fin64)(x)
#define fp_signbit(x) _Generic((x), float: fp_sign32, default: fp_sign64)(x)

/* a total order for sorting: numbers ascending, every NaN after them (qsort needs a strict weak order whatever the data) */
static inline int fp_cmp(double a, double b)
{
    const int na = fp_nan64(a), nb = fp_nan64(b);
    return na | nb ? na - nb : (a > b) - (a < b);
}
/* a < b and a <= b that are false when either is NaN whatever the optimiser assumes: what a test's tolerance check wants,
   so that a NaN result fails ("!(err <= tol)" is not that under fast-math; "!fp_le(err, tol)" is) */
static inline int fp_lt(double a, double b) { return !fp_nan64(a) && !fp_nan64(b) && a < b; }
static inline int fp_le(double a, double b) { return !fp_nan64(a) && !fp_nan64(b) && a <= b; }
/* x as an int when it is finite and inside [lo, hi] (rounded toward zero), else dflt: a cast of NaN or of a value out of range
   is undefined, and a range test alone does not stop a NaN once comparisons are taken for ordered */
static inline int fp_int(double x, int lo, int hi, int dflt) { return fp_fin64(x) && x >= lo && x <= hi ? (int)x : dflt; }

/* Denormal numbers flush to zero, as results (FTZ) and as operands (DAZ), from here on in this thread and in every thread it
   starts afterwards (a new thread takes its creator's MXCSR): what the device does in every kernel (NETSPEC 3), and no
   operation is ever a microcoded slow one. main() calls it first; nothing in ultra needs a denormal number. */
static inline void fp_flush_denormals(void)
{
#ifdef __x86_64__
    unsigned csr;
    __asm__ volatile("stmxcsr %0" : "=m"(csr));
    csr |= 0x8040u;
    __asm__ volatile("ldmxcsr %0" : : "m"(csr));
#endif
}

/* a function whose arithmetic is IEEE whatever the file's flags: no reordering, no contraction, no reciprocal, NaN and
   signed zeros honoured (gcc's spelling, which mcc takes; such a function is not inlined into fast code) */
#define FP_STRICT __attribute__((optimize("no-fast-math"), noinline))
