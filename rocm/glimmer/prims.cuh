// What the Glimmer kernels need of a Radeon: exchanges between the lanes of a wave of 32, dot4, dot2, WMMA.
//
// Generations: 10 (RDNA2, gfx103x), 11 (RDNA3, gfx11xx), 12 (RDNA4, gfx12xx).  tests/test_glimmer_amd.py compiles the same code for the
// processor, once for each generation, over an imitation of these instructions (tests/radeon_on_cpu).
#pragma once
#include <cstdint>
#ifndef GLA_GEN
#if defined(__GFX10__)
#define GLA_GEN 10
#elif defined(__GFX11__)
#define GLA_GEN 11
#elif defined(__GFX12__)
#define GLA_GEN 12
#else
#define GLA_GEN 0                       // the host pass
#endif
#endif
// WMMA reads 16 bytes of a row in every lane.  RDNA3 wants them all in both halves of the wave, RDNA4 the half of its lane.
#define GLA_WMMA   (GLA_GEN >= 11)
#define GLA_HALVES (GLA_GEN == 11 ? 2 : 1)

// A kernel whose blocks stay in half a processor, so that their waves share one first-level cache.
#if GLA_GEN && !defined(__CUDA_ON_CPU__)
#define GLA_CU __attribute__((target("cumode")))
#else
#define GLA_CU
#endif

#if GLA_GEN
#define GLA_CODE(...) __VA_ARGS__
#else
#define GLA_CODE(...)
#endif
#ifndef __CUDA_ON_CPU__
static __device__ __forceinline__ uint32_t gla_lds(const void *p) { return (uint32_t)(uintptr_t)(__attribute__((address_space(3))) const char *)p; }

static __device__ __forceinline__ void gla_copy16(uint32_t dst, const void *src) {
    GLA_CODE(*(__attribute__((address_space(3))) uint4 *)(uintptr_t)dst = *(const uint4 *)src;)
}
#else
static uint32_t gla_lds(const void *p) { return (uint32_t)((const char *)p - shim_smem); }
static void gla_copy16(uint32_t dst, const void *src) { memcpy(shim_smem + (int32_t)dst, src, 16); }
#endif

// Lane l takes the value of lane l ^ o, o one of 1, 2, 4, 8, 16.
static __device__ __forceinline__ uint32_t gla_xor32(uint32_t v, int o) {
    uint32_t r = v;
    GLA_CODE(
        if (o == 16) r = __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, true, false);
        else {
            const uint32_t x = 0x11111111u*(uint32_t)o;
            r = __builtin_amdgcn_permlane16(v, v, 0x76543210u ^ x, 0xFEDCBA98u ^ x, true, false);
        }
    )
    return r;
}
static __device__ __forceinline__ float gla_shfl_xor(float v, int o) { return __uint_as_float(gla_xor32(__float_as_uint(v), o)); }
static __device__ __forceinline__ uint32_t gla_shfl_xor(uint32_t v, int o) { return gla_xor32(v, o); }
static __device__ __forceinline__ int gla_shfl_xor(int v, int o) { return (int)gla_xor32((uint32_t)v, o); }
// Lane l takes the value of lane 4*n + l % 4.
static __device__ __forceinline__ uint32_t gla_quad(uint32_t v, int n) {
    uint32_t r = v;
    GLA_CODE(
        const uint32_t s = 0x32103210u + 0x44444444u*(uint32_t)(n & 3);
        const uint32_t in = __builtin_amdgcn_permlane16(v, v, s, s, true, false), out = __builtin_amdgcn_permlanex16(v, v, s, s, true, false);
        r = (int)((threadIdx.x >> 4) & 1) == n >> 2 ? in : out;
    )
    return r;
}
// A value that is the same in all the lanes, told to the compiler.
static __device__ __forceinline__ int gla_same(int v) {
    GLA_CODE(v = (int)__builtin_amdgcn_readfirstlane((uint32_t)v);)
    return v;
}

// c + the 4 products of signed bytes
static __device__ __forceinline__ int gla_dot4(uint32_t a, uint32_t b, int c) {
#if GLA_GEN == 10
    return __builtin_amdgcn_sdot4((int)a, (int)b, c, false);
#elif GLA_GEN >= 11
    return __builtin_amdgcn_sudot4(true, (int)a, true, (int)b, c, false);
#else
    return c;
#endif
}
// a unsigned, b signed.  RDNA2 multiplies bytes of the same kind only: the high bit of a goes apart.
static __device__ __forceinline__ int gla_dot4u(uint32_t a, uint32_t b, int c) {
#if GLA_GEN == 10
    return __builtin_amdgcn_sdot4((int)(a & 0x7F7F7F7Fu), (int)b, c, false) + (__builtin_amdgcn_sdot4((int)((a >> 7) & 0x01010101u), (int)b, 0, false)*128);
#elif GLA_GEN >= 11
    return __builtin_amdgcn_sudot4(false, (int)a, true, (int)b, c, false);
#else
    return c;
#endif
}
// c + the 2 products of halves
static __device__ __forceinline__ float gla_dot2(uint32_t a, uint32_t b, float c) {
#if GLA_GEN
    typedef _Float16 h2 __attribute__((__vector_size__(4)));
    h2 x, y; __builtin_memcpy(&x, &a, 4); __builtin_memcpy(&y, &b, 4);
    return __builtin_amdgcn_fdot2(x, y, c, false);
#else
    return c;
#endif
}

// 16 x 16 products over 16 k.  a: row l % 16 of A, b: row l % 16 of B (words of k, the same order in both); RDNA3: 4 words, RDNA4: 2 of
// them, those of the half l / 16.  Lane l adds to c[j] the product of an A row (gla_slot) and the B row l % 16.
static __device__ __forceinline__ void gla_wmma_i8(int (&c)[8], const uint32_t *a, const uint32_t *b) {
#if GLA_GEN >= 11
    typedef int i32x8 __attribute__((__vector_size__(32)));
    i32x8 v; __builtin_memcpy(&v, c, 32);
#if GLA_GEN == 11
    typedef int ix __attribute__((__vector_size__(16)));
    ix x, y; __builtin_memcpy(&x, a, 16); __builtin_memcpy(&y, b, 16);
    v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x, true, y, v, false);
#else
    typedef int ix __attribute__((__vector_size__(8)));
    ix x, y; __builtin_memcpy(&x, a, 8); __builtin_memcpy(&y, b, 8);
    v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, x, true, y, v, false);
#endif
    __builtin_memcpy(c, &v, 32);
#endif
}
// The same over 16 halves: 8 words, or the 4 of the half.
static __device__ __forceinline__ void gla_wmma_f16(float (&c)[8], const uint32_t *a, const uint32_t *b) {
#if GLA_GEN >= 11
    typedef float f32x8 __attribute__((__vector_size__(32)));
    f32x8 v; __builtin_memcpy(&v, c, 32);
#if GLA_GEN == 11
    typedef _Float16 hx __attribute__((__vector_size__(32)));
    hx x, y; __builtin_memcpy(&x, a, 32); __builtin_memcpy(&y, b, 32);
    v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x, y, v);
#else
    typedef _Float16 hx __attribute__((__vector_size__(16)));
    hx x, y; __builtin_memcpy(&x, a, 16); __builtin_memcpy(&y, b, 16);
    v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x, y, v);
#endif
    __builtin_memcpy(c, &v, 32);
#endif
}

// Reads of memory do not move across: what is asked for early takes registers early.
#define GL_ORDER() asm volatile("" ::: "memory")
// The value is computed here, not when the compiler sees fit: what it is made from leaves its registers.
#if GLA_GEN && !defined(__CUDA_ON_CPU__)
#define GL_NOW(v) asm volatile("" : "+v"(v))
#else
#define GL_NOW(v) (void)0
#endif

// Lane l gets in c[j] the products of an A row: 2*j + l / 16 on RDNA3, 8*(l / 16) + j on RDNA4.  For a row, its index 8*(l / 16) + j.
static __device__ __forceinline__ int gla_slot(int a) { return GLA_GEN == 11 ? (a >> 1) + 8*(a & 1) : a; }
