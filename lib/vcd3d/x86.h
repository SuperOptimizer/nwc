/* For lib/vcd3d/*.c: VC-Delta3D's own AVX2 kernels, picked where the program runs (cpuid), through mcc. They give the plain C
   kernels' bytes (its rule, and test zarr_vcd3d) at about a seventh of the time: mcc does not vectorise the plain ones.
   Its AVX-512 forms stay out: they need 34 intrinsics that mcc's immintrin.h does not have. These stand here as zeros so that
   the sources compile unmodified, and the test for "avx512.." says no, so nothing calls them. Another compiler gets its own header. */
#if defined(__mcc__) && defined(__x86_64__)
#include <immintrin.h>
#define __builtin_cpu_supports(x) ((x)[3] == '5' ? 0 : __builtin_cpu_supports(x))   /* "avx512f", "avx512bw", "avx512vl"; "avx2" */
#define VCD3_X ((__m128i){0})
#define VCD3_Y ((__m256i){0})
#define VCD3_Z ((__m512i){0})
#define vcn_lc_activity32(e, ri) VCD3_Z   /* (left out by the sources for a __GNUC__ under 11) */
#define _mm512_castsi256_si512(...) VCD3_Z
#define _mm512_cvtepu16_epi32(...) VCD3_Z
#define _mm512_cvtepu8_epi16(...) VCD3_Z
#define _mm512_cvtepu8_epi32(...) VCD3_Z
#define _mm512_i32gather_epi32(...) VCD3_Z
#define _mm512_inserti64x4(...) VCD3_Z
#define _mm512_madd_epi16(...) VCD3_Z
#define _mm512_maddubs_epi16(...) VCD3_Z
#define _mm512_mask_blend_epi16(...) VCD3_Z
#define _mm512_mask_blend_epi32(...) VCD3_Z
#define _mm512_mask_srli_epi32(...) VCD3_Z
#define _mm512_maskz_compress_epi32(...) VCD3_Z
#define _mm512_maskz_mov_epi16(...) VCD3_Z
#define _mm512_max_epi16(...) VCD3_Z
#define _mm512_min_epi16(...) VCD3_Z
#define _mm512_mullo_epi16(...) VCD3_Z
#define _mm512_permutex2var_epi64(...) VCD3_Z
#define _mm512_permutexvar_epi32(...) VCD3_Z
#define _mm512_setr_epi32(...) VCD3_Z
#define _mm512_setr_epi64(...) VCD3_Z
#define _mm512_slli_epi16(...) VCD3_Z
#define _mm512_srai_epi16(...) VCD3_Z
#define _mm512_srli_epi16(...) VCD3_Z
#define _mm512_srlv_epi32(...) VCD3_Z
#define _mm512_unpackhi_epi8(...) VCD3_Z
#define _mm512_unpacklo_epi8(...) VCD3_Z
#define _mm512_castsi512_si256(...) VCD3_Y
#define _mm512_cvtepi16_epi8(...) VCD3_Y
#define _mm512_cvtepi32_epi16(...) VCD3_Y
#define _mm512_extracti64x4_epi64(...) VCD3_Y
#define _mm512_cvtepi32_epi8(...) VCD3_X
#define _mm512_cmpeq_epi16_mask(...) 0
#define _mm512_cmpge_epu32_mask(...) 0
#define _mm512_reduce_add_epi32(...) 0
#endif
