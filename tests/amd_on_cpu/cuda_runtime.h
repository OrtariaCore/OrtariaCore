// What the packed kernels ask of a Radeon, on the processor: the blocks and barriers of ../cuda_on_cpu, and the instructions of the
// card one by one.  -D__GFX11__ or -D__GFX12__ chooses the generation, neither is RDNA2 (without matrix instructions).
// The matrix instructions follow the layouts written in rocm/ds4_amd_tiles.cuh: this checks the kernels against that description, not the
// description against a card.
#pragma once
#define __shfl_xor_sync shim_shfl_xor
#include <unistd.h>
#include "../cuda_on_cpu/cuda_runtime.h"
#undef __shfl_xor_sync
#undef __shared__
#define __shared__ static
#define __HIP_PLATFORM_AMD__ 1
#if !defined(__GFX11__) && !defined(__GFX12__)
#define __gfx1030__ 1
#endif
typedef void *cudaStream_t; typedef void *cudaEvent_t;
template <class T> static T __shfl_xor_sync(uint32_t, T v, int o) { static_assert(sizeof(T) == 4, ""); float f, r; memcpy(&f, &v, 4); r = shim_shfl_xor(~0u, f, o); memcpy(&v, &r, 4); return v; }
// one value of each lane of the wave, before any lane goes on
template <class F> static uint32_t shim_lanes(uint32_t v, F f) {
    static uint32_t in[32][32], out[32][32]; const int w = shim.now >> 5, l = shim.now & 31;
    in[w][l] = v; shim_wait(shim_warp(), [&] { memcpy(out[w], in[w], sizeof out[w]); }); const uint32_t r = f((const uint32_t *)out[w], l); __syncwarp(); return r;
}
template <class T, class F> static T shim_lanes_of(T v, F from) { static_assert(sizeof(T) == 4, ""); uint32_t u; memcpy(&u, &v, 4); u = shim_lanes(u, [&](const uint32_t *o, int l) { const int k = from(l); return k < 0 || k > 31 ? o[l] : o[k]; }); memcpy(&v, &u, 4); return v; }
template <class T> static T __shfl_down_sync(uint32_t, T v, int d) { return shim_lanes_of(v, [=](int l) { return l + d; }); }
template <class T> static T __shfl_up_sync(uint32_t, T v, int d) { return shim_lanes_of(v, [=](int l) { return l - d; }); }
template <class T> static T __shfl_sync(uint32_t, T v, int k) { return shim_lanes_of(v, [=](int) { return k & 31; }); }
static inline uint32_t __ballot_sync(uint32_t, bool b) { return shim_lanes(b, [](const uint32_t *o, int) { uint32_t m = 0; for (int i = 0; i < 32; ++i) m |= (o[i] != 0u) << i; return m; }); }
static inline uint32_t __match_any_sync(uint32_t, uint32_t v) { return shim_lanes(v, [](const uint32_t *o, int l) { uint32_t m = 0; for (int i = 0; i < 32; ++i) m |= (uint32_t)(o[i] == o[l]) << i; return m; }); }
static inline int __ffs(uint32_t v) { return __builtin_ffs((int)v); }
static inline uint32_t atomicAdd(uint32_t *p, uint32_t v) { const uint32_t o = *p; *p += v; return o; }
static inline uint32_t atomicOr(uint32_t *p, uint32_t v) { const uint32_t o = *p; *p |= v; return o; }
static inline uint32_t atomicMax(uint32_t *p, uint32_t v) { const uint32_t o = *p; if (v > o) *p = v; return o; }
static inline int atomicMax(int *p, int v) { const int o = *p; if (v > o) *p = v; return o; }
static inline int __float_as_int(float f) { int v; memcpy(&v, &f, 4); return v; }
static inline int __float2int_rn(float x) { return (int)rintf(x); }
static inline long long __float2ll_rn(float x) { return llrintf(x); }
static inline uint32_t __float_as_uint(float f) { uint32_t v; memcpy(&v, &f, 4); return v; }
static inline float __fdiv_rn(float a, float b) { return a/b; }
static inline unsigned long long atomicAdd(unsigned long long *p, unsigned long long v) { const unsigned long long o = *p; *p += v; return o; }

static inline int shim_bytes(uint32_t a, uint32_t b) { int c = 0; for (int i = 0; i < 32; i += 8) c += (int)(int8_t)(a >> i)*(int)(int8_t)(b >> i); return c; }
static inline int __builtin_amdgcn_sdot4(uint32_t a, uint32_t b, int c, bool) { return c + shim_bytes(a, b); }
static inline int __builtin_amdgcn_sudot4(bool sa, uint32_t a, bool sb, uint32_t b, int c, bool) { if (!sa || !sb) exit(1); return c + shim_bytes(a, b); }
// v_perm_b32: bytes 0-3 are those of the second operand, 4-7 those of the first
static inline uint32_t __builtin_amdgcn_perm(uint32_t hi, uint32_t lo, uint32_t s) { uint32_t r = 0; for (int i = 0; i < 4; ++i) { const uint32_t k = (s >> 8*i) & 255; r |= (uint32_t)(uint8_t)((k < 4 ? lo >> 8*k : k < 8 ? hi >> 8*(k - 4) : 0u)) << 8*i; } return r; }

// A wave gives 16 rows of A and 16 columns of B, 16 values of type V each, and takes 8 results a lane.
template <class V, class S, class Side, class Out> static Out shim_tiles(const Side &a, const Side &b, const Out &c) {
    enum { HERE = sizeof(Side)/sizeof(V) };                 // 16 values, or 8 of them
    static V A_[8][32][16], B_[8][32][16]; static S C_[8][32][8], R_[8][32][8];
    const int l = shim.now & 31, wave = shim.now >> 5;
    V (*const A)[16] = A_[wave], (*const B)[16] = B_[wave]; S (*const C)[8] = C_[wave], (*const R)[8] = R_[wave];
    memcpy(A[l], &a, sizeof a); memcpy(B[l], &b, sizeof b); memcpy(C[l], &c, sizeof c);
    shim_wait(shim_warp(), [&] {
        const auto side = [&](const V (*m)[16], int i, int k) {
            if (HERE == 8) return m[k < 8 ? i : i + 16][k & 7];
            if (memcmp(m[i], m[i + 16], sizeof m[i])) { puts("FAIL: lanes 16-31 do not repeat lanes 0-15"); fflush(stdout); _exit(1); }
            return m[i][k];
        };
        for (int i = 0; i < 32; ++i) for (int j = 0; j < 8; ++j) {
            const int row = HERE == 8 ? j + 8*(i >> 4) : 2*j + (i >> 4); S s = C[i][j];
            for (int k = 0; k < 16; ++k) s += (S)side(A, row, k)*(S)side(B, i & 15, k);
            R[i][j] = s;
        }
    });
    Out o; memcpy(&o, R[l], sizeof o); __syncwarp(); return o;
}
#define __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(sa, a, sb, b, c, clamp) shim_tiles<int8_t, int>(a, b, c)
#define __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12 __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c) shim_tiles<_Float16, float>(a, b, c)
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12 __builtin_amdgcn_wmma_f32_16x16x16_f16_w32

static dim3 gridDim(1, 1, 1);                               // the test sets it for the kernels that read it
static inline void __threadfence_system() {}
#ifndef SHIM_UINT3
struct uint3 { unsigned x, y, z; };
static inline uint3 make_uint3(unsigned x, unsigned y, unsigned z) { return {x, y, z}; }
#endif
enum cudaError_t { cudaSuccess = 0 };
enum { cudaDevAttrMultiProcessorCount };
static inline cudaError_t cudaGetDevice(int *d) { *d = 0; return cudaSuccess; }
static inline cudaError_t cudaDeviceGetAttribute(int *v, int, int) { *v = 96; return cudaSuccess; }
struct hipDeviceProp_t { char gcnArchName[256]; };
enum { hipSuccess = 0 };
static inline int hipGetDevice(int *d) { return *d = 0; }
static inline int hipGetDeviceProperties(hipDeviceProp_t *p, int) { strcpy(p->gcnArchName, "gfx1100:sramecc-"); return 0; }
#include "../../rocm/ds4_amd_math.cuh"
