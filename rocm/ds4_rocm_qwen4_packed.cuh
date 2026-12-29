// Qwen4 with its packed experts on Radeon: the file of the NVIDIA cards, with what it asks of the file that includes it.
//
// rocm/ds4_rocm_qwen4.cuh stays the Qwen4 of Strix Halo (make strix-halo): it reads GGUF experts one by one and knows neither the
// types 18 and 22 of the packed experts, nor the draft, nor the experts kept in RAM.
// The tile kernels of ds4_qwen4_cuda.cuh are for sm_80 and later (__CUDA_ARCH__ is 0 here): its scalar kernels run in their place, and those of
// rocm/qwen4_attention_amd.cuh for the attention of the prompts on RDNA3 and RDNA4.
#pragma once
#include "ds4_amd_tiles.cuh"

// cuda_decode_stream(): the stream by default, from ds4_deepseek41_cuda.cuh
static inline int ds4_cuda_attn_tokentile_arch_ok(void) { return 0; }
static const char *cuda_resolve_weight_ptr(const void *model_map, uint64_t offset, uint64_t bytes, int logical_tier, const char *label) {
    (void)logical_tier;                                     // one card
    return cuda_model_range_ptr(model_map, offset, bytes, label);
}

// Halves kept as a value and what it lost are added back: the compiler must not simplify that.
static inline cublasHandle_t cuda_cublas_for_tier(int) { return g_cublas; }
#pragma float_control(precise, on, push)
#include "../ds4_qwen4_cuda.cuh"
#pragma float_control(pop)
