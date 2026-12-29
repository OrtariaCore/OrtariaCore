// The vision of Mistral 5 (ds4_mistral5_vision.cuh) on a Radeon card: what that file takes from ds4_cuda.cu, then the file itself.
// Its products of matrices are those of hipBLAS (gfx1031, gfx1032: rocm/ds4_amd_products.cuh), in FP32 as on NVIDIA (DS4_M5_VISION_FP16=1: FP16 inputs).
#pragma once
#define cudaDataType hipDataType
#ifndef cublasGetMathMode              // rocm/ds4_amd_no_library.cuh
#define cublasGetMathMode hipblasGetMathMode
#endif

// block_sum_f32_256() of ds4_cuda.cu, the same order of additions
__device__ __forceinline__ static float block_sum_f32_256(float v, float *partial) {
    const uint32_t t = threadIdx.x;
    partial[t] = v;
    __syncthreads();
    if (t < 32u) {
        v = ((partial[t] + partial[t + 128u]) + (partial[t + 64u] + partial[t + 192u])) +
            ((partial[t + 32u] + partial[t + 160u]) + (partial[t + 96u] + partial[t + 224u]));
        for (uint32_t s = 16u; s; s >>= 1u) v += __shfl_down_sync(0xffffffffu, v, s);
        if (t == 0u) partial[0] = v;
    }
    __syncthreads();
    return partial[0];
}
#include "../ds4_mistral5_vision.cuh"
