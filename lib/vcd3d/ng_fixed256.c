/* VC-Delta3D (third_party/vc_delta3d, vendored unmodified): src/ng/ng_fixed.c for 256^3 blocks, as its CMake builds it */
#pragma GCC optimize("no-fast-math", "fp-contract=off")
#define VCN_NO_AVX2 1
#define VCN_NO_SIMD 1
#define VC_DELTA3D_MODERN 1
#define NG_FIXED_GEOMETRY 256
#define NG_BLOCK_DIM 256
#include "../../third_party/vc_delta3d/src/ng/ng_fixed.c"
