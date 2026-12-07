#pragma once
/* bf16 (fp32's top 16 bits) of the tower's residual stream m_0 .. m_8 (NETSPEC 3): stored round-to-nearest-even, read back exactly.
   Integer arithmetic only (fast math), the same on host and device (conv.cu's epilogue, bf16_rn_bits). A NaN stays a NaN (quiet);
   an infinity stays one, finite values beyond bf16's range round to it as RN does. */
#include <stdint.h>
#include <string.h>

static inline uint16_t bf16_from_u32(uint32_t u)
{
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)(u >> 16 | 0x40u);   /* NaN: keep it one (RN's carry could make it inf) */
    return (uint16_t)((u + 0x7fffu + (u >> 16 & 1u)) >> 16);
}
static inline uint16_t bf16_from_f32(float x)
{
    uint32_t u;
    memcpy(&u, &x, 4);
    return bf16_from_u32(u);
}
static inline float bf16_to_f32(uint16_t h)
{
    const uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static inline float bf16_round(float x) { return bf16_to_f32(bf16_from_f32(x)); }
