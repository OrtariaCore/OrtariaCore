// The integer steps of the packed kernels on Radeon.  tests/test_amd_kernels.py runs this text on the processor.
#pragma once
#include <stdint.h>

namespace ds4_amd {
// c + the four products of signed bytes: sdot4 on RDNA2, sudot4 with both sides signed from RDNA3 on.
static __device__ __forceinline__ int dot4(uint32_t a, uint32_t b, int c) {
#if defined(__GFX11__) || defined(__GFX12__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__GFX10_3_GENERIC__)   // hipcc has no __GFX10_3__
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    for (int i = 0; i < 32; i += 8) c += (int)(int8_t)(a >> i)*(int)(int8_t)(b >> i);
    return c;
#endif
}
// __byte_perm in one v_perm_b32 once its four selectors are spread over four bytes
static __device__ __forceinline__ uint32_t perm(uint32_t a, uint32_t b, uint32_t s) {
    s = (s | s << 8) & 0x00FF00FFu; s = (s | s << 4) & 0x07070707u;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ON_CPU__)
    return __builtin_amdgcn_perm(b, a, s);
#else
    return a ^ b ^ s;
#endif
}
}
static __device__ __forceinline__ uint32_t __vadd4(uint32_t a, uint32_t b) { return ((a & 0x7F7F7F7Fu) + (b & 0x7F7F7F7Fu)) ^ ((a ^ b) & 0x80808080u); }
