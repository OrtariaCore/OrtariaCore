// BF16 matrices times many columns, in halves on the tensor cores: reading a prompt with fewer steps than batch_bf16.
//
// A power of two goes into the operands: a block turns 64 rows into halves once, in shared memory, and the activations become halves
// in registers; the products add up in FP32 with nothing to fold.  The weights serve 128 columns, and the activations 64 rows.  The
// results are not those of batch_bf16 to the last bit, but do not depend on the other columns either.  The packed matrices went that
// way too: 0.6 to 0.9 times the speed of iq_batch.cuh on a 3090, so that was taken out.
// The idea of folding the scales into FP16 operands, with the values of a group of 16 in the same order on both sides so that int8
// activations only need registers, is that of Strata 0.2.44 (moe_fused_iq.cu, STRATA_PF_FUSED_F16; MIT, Copyright (c) 2026 Niko1221
// and the Strata contributors).  The kernel is ours.
#pragma once
#include <stdlib.h>
#include "iq_batch.cuh"

namespace m5iq {

#define IQ_HALF_UNIT 64.0f                                 // of the weights: their scales stay normal halves
#ifndef __HIP_PLATFORM_AMD__
static __device__ __forceinline__ void mma16h(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
static __device__ __forceinline__ uint32_t bits(half2 h) { return *(const uint32_t *)&h; }
#ifdef __HIP_PLATFORM_AMD__
#include "../../rocm/iq_half_amd.cuh"
#else
// 64 rows a tile.  The activations are the floats `x`, the scales of their int8 give the power of two.  Blocks as in `batch`: `across` swaps x and z.
template <int NT>
static __global__ void __launch_bounds__(256, 2) halves(const batch_args a, const float *x) {
    constexpr int NC = NT*32, RB = 32*m5r_bytes_dev(M5R_BF16);
    const int e = blockIdx.y, tile = (a.across ? blockIdx.z : blockIdx.x)*2, b0 = a.bounds ? a.bounds[e] : 0, b1 = a.bounds ? a.bounds[e + 1] : a.n;
    const int at = (b0 & ~7) + (a.across ? blockIdx.x : blockIdx.z)*NC;
    if (at >= b1 || b0 >= b1) return;
    __shared__ __align__(16) uint8_t W[64*IQ_ROW];          // 128 halves of 64 rows
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wm = warp & 1, nt = warp >> 1, r0 = lane >> 2, k4 = lane & 3;       // 2 x 4 warps: 32 rows x 8*NT columns each
    const uint64_t one = (uint64_t)(a.cols/256)*RB;         // 32 rows
    const int id = a.xmap ? a.xmap[e] : e;
    const char *w = (a.addr ? a.addr[id] + a.off : a.w + (uint64_t)id*a.stride) + tile*one + (wm ? one : 0);
    const bool there = !wm || tile*32 + 32 < a.rows;      // the last tile may have 32 rows
    const bool none = !there || at + nt*8 >= b1;
    // activations: 8 columns together, their scales, and for each column the power of two that brings its largest value to 1 .. 2
    int64_t g[NT]; float unit[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        g[i] = min(at/8 + nt + 4*i, (a.n - 1)/8);
        const float2 *const s = a.s + g[i]*(a.cols/4) + r0;
        float m = 0.0f;
        if (!none) for (int b = k4; b < a.cols/32; b += 4) m = fmaxf(m, s[b*8].x);
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1)); m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
        // of the smallest columns and of the largest, the nearest power whose product with IQ_HALF_UNIT and inverse are floats
        const int ex = min(max((int)(__float_as_uint(m*127.0f) >> 23), 8), 253);
        unit[i] = __uint_as_float((uint32_t)(254 - ex) << 23);
    }
    float acc[NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int m = 0; m < 2; ++m) acc[i][m][0] = acc[i][m][1] = acc[i][m][2] = acc[i][m][3] = 0.0f;
    __syncthreads();
    for (int s = 0; s < a.cols/128; ++s) {                  // 128 weights of the rows, a warp 32 of them
        if (there) {
            uint4 *const o = (uint4 *)(W + (wm*32 + lane)*IQ_ROW + nt*64);
            const uint4 *const z = (const uint4 *)(w + (s >> 1)*(uint64_t)RB) + ((s & 1)*16 + nt*4)*32 + lane;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4 p = z[2*h*32], q = z[(2*h + 1)*32];
                const auto cv = [](uint32_t v) { return bits(__floats2half2_rn(__uint_as_float(v << 16)*IQ_HALF_UNIT, __uint_as_float(v & 0xFFFF0000u)*IQ_HALF_UNIT)); };
                o[2*h] = make_uint4(cv(p.x), cv(p.z), cv(q.x), cv(q.z)); o[2*h + 1] = make_uint4(cv(p.y), cv(p.w), cv(q.y), cv(q.w));
            }
        }
        __syncthreads();
        if (!none) {
            const uint32_t *const W0 = (const uint32_t *)(W + (wm*32 + r0)*IQ_ROW) + k4;
#pragma unroll
            for (int k = 0; k < 8; ++k) {                   // 16 weights
                uint32_t A[2][4];
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const uint32_t *const r = W0 + m*16*(IQ_ROW/4) + 8*k;
                    A[m][0] = r[0]; A[m][1] = r[8*(IQ_ROW/4)]; A[m][2] = r[4]; A[m][3] = r[8*(IQ_ROW/4) + 4];
                }
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    const float4 v = ((const float4 *)(x + min(g[i]*8 + r0, (int64_t)a.n - 1)*a.cols + s*128 + k*16))[k4];
                    const uint32_t lo = bits(__floats2half2_rn(v.x*unit[i], v.y*unit[i])), hi = bits(__floats2half2_rn(v.z*unit[i], v.w*unit[i]));
                    mma16h(acc[i][0], A[0], lo, hi); mma16h(acc[i][1], A[1], lo, hi);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        const float u = 1.0f/(unit[i]*IQ_HALF_UNIT);        // of the column: a power of two
        const float u0 = __shfl_sync(0xFFFFFFFFu, u, 8*k4), u1 = __shfl_sync(0xFFFFFFFFu, u, 8*k4 + 4);      // the sums lie by columns 2*k4 and the next
#pragma unroll
        for (int m = 0; m < 2; ++m) { acc[i][m][0] *= u0; acc[i][m][1] *= u1; acc[i][m][2] *= u0; acc[i][m][3] *= u1; }
    }
    if (none) return;
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = at + (nt + 4*i)*8 + 2*k4 + j;
            if (c < b0 || c >= b1) continue;
            float *const o = a.out + (int64_t)(a.dst ? a.dst[c] : c)*a.rows + tile*32 + wm*32 + r0;
#pragma unroll
            for (int n = 0; n < 4; ++n) o[8*n] = acc[i][n >> 1][(n & 1)*2 + j];
        }
}

#endif

template <int NT> static void halves_go(const batch_args &a, const float *x, int n, int cols, cudaStream_t st) {
    const int tiles = (a.rows + 32)/64, groups = (cols + NT*32 - 1)/(NT*32);
    halves<NT><<<a.across ? dim3(groups, n, tiles) : dim3(tiles, n, groups), 256, 0, st>>>(a, x);
}
// n matrices, the largest of `most` columns, `off` more before its first one
static void halves_launch(const batch_args &a, const float *x, int n, int most, int off, cudaStream_t st) {
    // Fewer columns a block when wide ones would leave multiprocessors idle: 256 rows times 512 columns are 16 blocks of 128 columns.
    static const int spread = [] { const char *v = getenv("DS4_IQ_HALF_SPREAD"); return processors()*(v && *v ? atoi(v) : 100)/100; }();      // percent; same bits
    const int tiles = (a.rows + 32)/64; int nt = most <= 32 ? 1 : most <= 64 ? 2 : 4;
    while (nt > 1 && (int64_t)n*tiles*((most + off + nt*32 - 1)/(nt*32)) < spread) nt /= 2;
    if (nt == 1) halves_go<1>(a, x, n, most + off, st);
    else if (nt == 2) halves_go<2>(a, x, n, most + off, st);
    else halves_go<4>(a, x, n, most + off, st);
}

}  // namespace m5iq
