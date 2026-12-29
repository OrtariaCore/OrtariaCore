// RDNA2 has no matrix instruction and rocWMMA refuses to be compiled for it.  The kernels that use it are never launched there
// (ds4_amd::generation()): they only have to compile, and do nothing.
#pragma once
namespace rocwmma {
struct matrix_a; struct matrix_b; struct accumulator; struct row_major; struct col_major;
enum layout_t { mem_row_major, mem_col_major };
template <class Use, int M, int N, int K, class T, class Layout = void> struct fragment {};
template <class F, class T> static __device__ __forceinline__ void fill_fragment(F &, T) {}
template <class F, class P> static __device__ __forceinline__ void load_matrix_sync(F &, const P *, uint32_t) {}
template <class C, class A, class B> static __device__ __forceinline__ void mma_sync(C &, const A &, const B &, const C &) {}
template <class P, class F> static __device__ __forceinline__ void store_matrix_sync(P *, const F &, uint32_t, layout_t) {}
template <class P, class F> static __device__ __forceinline__ void store_matrix_sync(P *, const F &, uint32_t) {}
}
