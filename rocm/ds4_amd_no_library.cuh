// hipBLAS, rocBLAS and hipBLASLt are left out of a program for gfx1031 or gfx1032 (-DDS4_ROCM_OWN_PRODUCTS, set by the Makefile): their
// packages have no file for these chips, and rocBLAS stops the program at the first product.  Only their headers are read, for the types;
// the products that ds4_rocm.cu asks of hipBLAS by its CUDA names are those of ds4_amd_products.cuh.  They go to the default stream, as
// with a handle of hipBLAS that was given no other.
#pragma once
#include "ds4_amd_products.cuh"

namespace ds4_products {
static hipblasMath_t math_mode = HIPBLAS_DEFAULT_MATH;       // kept to be given back: every sum is in FP32 anyway
static hipblasStatus_t create(hipblasHandle_t *h) { static int one; *h = (hipblasHandle_t)&one; return HIPBLAS_STATUS_SUCCESS; }
static hipblasStatus_t destroy(hipblasHandle_t) { return HIPBLAS_STATUS_SUCCESS; }
static hipblasStatus_t set_math(hipblasHandle_t, hipblasMath_t m) { math_mode = m; return HIPBLAS_STATUS_SUCCESS; }
static DS4_ROCM_UNUSED hipblasStatus_t get_math(hipblasHandle_t, hipblasMath_t *m) { *m = math_mode; return HIPBLAS_STATUS_SUCCESS; }

template <class In, class Out> static hipblasStatus_t launch(const job &g, int count) {
    product<In, Out><<<blocks(g, count), LANES, 0, 0>>>(g);
    const hipError_t e = hipGetLastError();
    if (e == hipSuccess) return HIPBLAS_STATUS_SUCCESS;
    fprintf(stderr, "ds4: ROCm product of %d x %d x %d failed: %s\n", g.m, g.n, g.k, hipGetErrorString(e));
    return HIPBLAS_STATUS_INTERNAL_ERROR;
}
static hipblasStatus_t batch(hipblasHandle_t, hipblasOperation_t ta, hipblasOperation_t tb, int m, int n, int k, const void *alpha,
                             const void *a, hipDataType type_a, int lda, long long next_a, const void *b, hipDataType type_b, int ldb, long long next_b,
                             const void *beta, void *c, hipDataType type_c, int ldc, long long next_c, int count, hipblasComputeType_t, hipblasGemmAlgo_t) {
    job g;
    if (count < 0 || !alpha || !beta || !describe(g, ta != HIPBLAS_OP_N, tb != HIPBLAS_OP_N, m, n, k, *(const float *)alpha, a, lda, next_a, b, ldb, next_b,
                                                  *(const float *)beta, c, ldc, next_c)) return HIPBLAS_STATUS_INVALID_VALUE;
    if (!m || !n || !count) return HIPBLAS_STATUS_SUCCESS;
    if (type_a == type_b && type_c == HIP_R_32F) switch (type_a) {
        case HIP_R_32F:  return launch<float, float>(g, count);
        case HIP_R_16F:  return launch<__half, float>(g, count);
        case HIP_R_16BF: return launch<bf16, float>(g, count);
        default: break;
    }
    if (type_a == type_b && type_c == HIP_R_16F && type_a == HIP_R_16F) return launch<__half, __half>(g, count);
    fprintf(stderr, "ds4: ROCm has no product of its own for types %d, %d and %d\n", (int)type_a, (int)type_b, (int)type_c);
    return HIPBLAS_STATUS_NOT_SUPPORTED;
}
static hipblasStatus_t one(hipblasHandle_t h, hipblasOperation_t ta, hipblasOperation_t tb, int m, int n, int k, const void *alpha, const void *a, hipDataType type_a,
                           int lda, const void *b, hipDataType type_b, int ldb, const void *beta, void *c, hipDataType type_c, int ldc, hipblasComputeType_t sums, hipblasGemmAlgo_t flags) {
    return batch(h, ta, tb, m, n, k, alpha, a, type_a, lda, 0, b, type_b, ldb, 0, beta, c, type_c, ldc, 0, 1, sums, flags);
}
static DS4_ROCM_UNUSED hipblasStatus_t floats(hipblasHandle_t h, hipblasOperation_t ta, hipblasOperation_t tb, int m, int n, int k, const float *alpha, const float *a, int lda,
                              const float *b, int ldb, const float *beta, float *c, int ldc) {
    return one(h, ta, tb, m, n, k, alpha, a, HIP_R_32F, lda, b, HIP_R_32F, ldb, beta, c, HIP_R_32F, ldc, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
}
static DS4_ROCM_UNUSED hipblasStatus_t floats_batch(hipblasHandle_t h, hipblasOperation_t ta, hipblasOperation_t tb, int m, int n, int k, const float *alpha, const float *a, int lda, long long next_a,
                                    const float *b, int ldb, long long next_b, const float *beta, float *c, int ldc, long long next_c, int count) {
    return batch(h, ta, tb, m, n, k, alpha, a, HIP_R_32F, lda, next_a, b, HIP_R_32F, ldb, next_b, beta, c, HIP_R_32F, ldc, next_c, count, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
}
}  // namespace ds4_products

#undef cublasCreate
#undef cublasDestroy
#undef cublasSetMathMode
#undef cublasSgemm
#undef cublasSgemmStridedBatched
#undef cublasGemmEx
#undef cublasGemmStridedBatchedEx
#define cublasCreate ds4_products::create
#define cublasDestroy ds4_products::destroy
#define cublasSetMathMode ds4_products::set_math
#define cublasGetMathMode ds4_products::get_math
#define cublasSgemm ds4_products::floats
#define cublasSgemmStridedBatched ds4_products::floats_batch
#define cublasGemmEx ds4_products::one
#define cublasGemmStridedBatchedEx ds4_products::batch
