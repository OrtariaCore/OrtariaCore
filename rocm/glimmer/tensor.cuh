// The products of the tensor cores of a GeForce, m16n8k32 and m16n8k16, with the instructions of a Radeon: for the kernels of
// cuda/glimmer whose data lie in that order and that are not worth another one (long reads, draft convolutions, images).
//
// Lane 4g+t has the rows g and g+8 of A and a quarter of their k, column g of B and the same quarter.  It multiplies its two rows
// by the 8 columns, read from the lanes 4n+t, then the four lanes of a row add their quarters, each keeping two columns.
#pragma once

// p[row][column], a quarter of the sum -> c[2*row + (column & 1)] of the columns 2t and 2t+1
template <typename T> static __device__ __forceinline__ void gla_quarters(T (&c)[4], const T (&p)[2][8]) {
    const int t = threadIdx.x & 3;
    const bool hi = t >> 1, odd = t & 1;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        T x[4], y[2];
#pragma unroll
        for (int n = 0; n < 4; ++n) x[n] = (hi ? p[i][n + 4] : p[i][n]) + gla_shfl_xor(hi ? p[i][n] : p[i][n + 4], 2);
#pragma unroll
        for (int n = 0; n < 2; ++n) y[n] = (odd ? x[n + 2] : x[n]) + gla_shfl_xor(odd ? x[n] : x[n + 2], 1);
        c[2*i] += y[0]; c[2*i + 1] += y[1];
    }
}
// c += rows * columns: a[2*k + row], b[k], two words of k; F(a, b, sum) adds the products of a word.
template <typename T, typename F> static __device__ __forceinline__ void gla_tensor(T (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], F dot) {
    T p[2][8];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        const uint32_t b0 = gla_quad(b[0], n), b1 = gla_quad(b[1], n);
#pragma unroll
        for (int i = 0; i < 2; ++i) p[i][n] = dot(a[2 + i], b1, dot(a[i], b0, (T)0));
    }
    gla_quarters(c, p);
}
static __device__ __forceinline__ void gla_tensor_i8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    gla_tensor(c, {a0, a1, a2, a3}, {b0, b1}, [](uint32_t x, uint32_t y, int s) { return gla_dot4(x, y, s); });
}
static __device__ __forceinline__ void gla_tensor_u8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    gla_tensor(c, {a0, a1, a2, a3}, {b0, b1}, [](uint32_t x, uint32_t y, int s) { return gla_dot4u(x, y, s); });
}
static __device__ __forceinline__ void gla_tensor_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    gla_tensor(c, a, {b0, b1}, [](uint32_t x, uint32_t y, float s) { return gla_dot2(x, y, s); });
}
static __device__ __forceinline__ void gla_tensor_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    gla_tensor(c, a, {b0, b1}, [](uint32_t x, uint32_t y, float s) {
        return fmaf(__uint_as_float(x & 0xFFFF0000u), __uint_as_float(y & 0xFFFF0000u), fmaf(__uint_as_float(x << 16), __uint_as_float(y << 16), s));
    });
}
