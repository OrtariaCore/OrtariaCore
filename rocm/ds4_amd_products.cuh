// Products of matrices without a library, for the Radeon chips that rocBLAS has no files for (gfx1031, gfx1032).
//
//   C = alpha op(A) op(B) + beta C, column by column as in BLAS, `count` times at fixed strides; A and B in FP32, FP16 or BF16, C in
//   FP32 or FP16, every sum in FP32.  No matrix instruction: RDNA2 has none.
//
// A block computes 64 x 64 results, a lane 4 x 4 of them: 32 terms of the sums at a time go to the memory of the block (17 KiB), then
// each lane adds its 16 products of each term.  The order of the additions is that of the terms, whatever the shape of the launch.
// tests/test_amd_kernels.py runs this text on the processor; rocm/ds4_amd_no_library.cuh gives it the names of hipBLAS.
#pragma once
#include <stdint.h>

namespace ds4_products {
struct bf16 { uint16_t bits; };
static __device__ __forceinline__ float value(float v) { return v; }
static __device__ __forceinline__ float value(__half v) { return __half2float(v); }
static __device__ __forceinline__ float value(bf16 v) { return __uint_as_float((uint32_t)v.bits << 16); }
static __device__ __forceinline__ void put(float &to, float v) { to = v; }
static __device__ __forceinline__ void put(__half &to, float v) { to = __float2half_rn(v); }

enum { SIDE = 64, DEPTH = 32, LANES = 256, STEP = SIDE/4 + 1 };      // STEP: a term every 68 words, not 64, else 32 lanes write to one bank
// term l of row i of op(A): a[i*row_a + l*term_a]; of column j of op(B): b[j*col_b + l*term_b]; result: c[i + j*col_c]
struct job {
    const void *a, *b; void *c;
    int64_t row_a, term_a, col_b, term_b, col_c, next_a, next_b, next_c;
    int m, n, k;
    float alpha, beta;
};
// false: sizes that BLAS refuses
static inline bool describe(job &g, bool ta, bool tb, int m, int n, int k, float alpha, const void *a, int lda, int64_t next_a,
                            const void *b, int ldb, int64_t next_b, float beta, void *c, int ldc, int64_t next_c) {
    const auto least = [](int v) { return v > 1 ? v : 1; };
    if (m < 0 || n < 0 || k < 0 || lda < least(ta ? k : m) || ldb < least(tb ? n : k) || ldc < least(m)) return false;
    g.a = a; g.b = b; g.c = c; g.m = m; g.n = n; g.k = k; g.alpha = alpha; g.beta = beta;
    g.row_a = ta ? lda : 1; g.term_a = ta ? 1 : lda; g.col_b = tb ? 1 : ldb; g.term_b = tb ? ldb : 1; g.col_c = ldc;
    g.next_a = next_a; g.next_b = next_b; g.next_c = next_c;
    return true;
}
static inline dim3 blocks(const job &g, int count) { return dim3((g.m + SIDE - 1)/SIDE, (g.n + SIDE - 1)/SIDE, count); }

// Terms first .. first + depth - 1 of 64 rows (or columns).  Neighbouring lanes read neighbouring values, along the terms or across them.
template <class T> static __device__ __forceinline__ void fetch(float4 (*to)[STEP], const T *from, int64_t row, int64_t term, int rows, int depth, int lane) {
    const bool across = row == 1;
    for (int e = lane; e < SIDE*DEPTH; e += LANES) {
        const int l = across ? e/SIDE : e%DEPTH, r = across ? e%SIDE : e/DEPTH;
        if (l < depth) ((float *)to[l])[r] = r < rows ? value(from[r*row + l*term]) : 0.0f;
    }
}
template <class In, class Out> __global__ void __launch_bounds__(LANES) product(job g) {
    __shared__ float4 a[DEPTH][STEP], b[DEPTH][STEP];
    const int t = threadIdx.x, my_row = t & 15, my_col = t >> 4, row = blockIdx.x*SIDE, col = blockIdx.y*SIDE;
    const In *const from_a = (const In *)g.a + blockIdx.z*g.next_a + row*g.row_a, *const from_b = (const In *)g.b + blockIdx.z*g.next_b + col*g.col_b;
    float s[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[j][i] = 0.0f;
    for (int first = 0; first < g.k; first += DEPTH) {
        const int depth = min((int)DEPTH, g.k - first);
        fetch(a, from_a + first*g.term_a, g.row_a, g.term_a, g.m - row, depth, t);
        fetch(b, from_b + first*g.term_b, g.col_b, g.term_b, g.n - col, depth, t);
        __syncthreads();
        for (int l = 0; l < depth; ++l) {
            const float4 u = a[l][my_row], v = b[l][my_col];
            const float x[4] = {u.x, u.y, u.z, u.w}, y[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i) s[j][i] = fmaf(x[i], y[j], s[j][i]);
        }
        __syncthreads();
    }
    Out *const to = (Out *)g.c + blockIdx.z*g.next_c;
    for (int j = 0; j < 4; ++j) for (int i = 0; i < 4; ++i) {
        const int r = row + my_row*4 + i, c = col + my_col*4 + j;
        if (r >= g.m || c >= g.n) continue;
        Out &o = to[r + c*g.col_c];
        put(o, g.beta == 0.0f ? g.alpha*s[j][i] : fmaf(g.alpha, s[j][i], g.beta*value(o)));        // beta 0: what was there is not read
    }
}
}  // namespace ds4_products
