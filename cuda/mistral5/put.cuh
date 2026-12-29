// Values that a kernel turns into int8 itself, with one scale for 32 of them: the bits of `quantize` (iq.cuh).
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

namespace m5iq {
// 4 values a lane, 8 lanes a scale: int8 activations, as `quantize`
static __device__ __forceinline__ void put4(const float4 v, int i, int8_t *q, float2 *s) {
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    const float d = m*(1.0f/127.0f), r = m > 0.0f ? 127.0f/m : 0.0f;
    const int a = __float2int_rn(v.x*r), b = __float2int_rn(v.y*r), c = __float2int_rn(v.z*r), e = __float2int_rn(v.w*r);
    ((uint32_t *)q)[i] = (a & 255) | (b & 255) << 8 | (c & 255) << 16 | (uint32_t)e << 24;
    int t = a + b + c + e;
#pragma unroll
    for (int o = 4; o; o >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, o);
    if ((i & 7) == 0) s[i >> 3] = make_float2(d, d*(float)t);
}
// A value a lane, a warp a scale: value `i` of a row, the same bits as `quantize`
static __device__ __forceinline__ void put1(float v, int64_t i, int8_t *q, float2 *s) {
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    const float d = m*(1.0f/127.0f), r = m > 0.0f ? 127.0f/m : 0.0f;
    int t = __float2int_rn(v*r);
    q[i] = (int8_t)t;
#pragma unroll
    for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, o);
    if ((i & 31) == 0) s[i >> 5] = make_float2(d, d*(float)t);
}
}
