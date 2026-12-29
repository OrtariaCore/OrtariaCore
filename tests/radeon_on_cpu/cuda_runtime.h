// What rocm/glimmer uses of a Radeon, on the processor: the threads of tests/cuda_on_cpu, and the instructions of a wave of 32 lanes
// written after the AMD ISA documents (permlane16, permlanex16, dot4, dot2) and, for the place of the results of WMMA, after ggml
// (mma.cuh).  GLA_GEN: 10, 11 or 12.  That a card does the same is for tests/glimmer_amd_check.cu to say, on that card.
#pragma once
#include "../cuda_on_cpu/cuda_runtime.h"
#undef __shared__
#define __shared__ static
#if GLA_GEN
#define GL_AMD 1
#endif
struct ushort2 { uint16_t x, y; }; struct uchar4 { uint8_t x, y, z, w; };
typedef int hipStream_t;
typedef int cudaStream_t;
alignas(64) static char shim_smem[GLA_GEN ? 65536 : 102400];
static uint32_t __float_as_uint(float f) { uint32_t v; memcpy(&v, &f, 4); return v; }
static int __float2int_rn(float f) { return (int)nearbyintf(f); }
static int __float_as_int(float f) { int v; memcpy(&v, &f, 4); return v; }
static void sincospif(float x, float *s, float *c) { *s = (float)sin(M_PI*x); *c = (float)cos(M_PI*x); }
static int __syncthreads_count(int p) {
    static int sum, out;
    sum += p != 0; shim_wait(shim.block, [] { out = sum; sum = 0; }); const int r = out; __syncthreads(); return r;
}

// All the lanes of the wave give their value, then F(values, lane) for each.
alignas(64) static char shim_room[2][32][32*256];
static unsigned char shim_turn[1024];
template <typename T, typename F> static auto shim_all(const T &v, F f) {
    // two rooms in turn: a lane writes in one while others still read the other, and nobody comes back to it before they have left
    static_assert(sizeof(T) <= 256, "room");
    const int now = shim.now, w = now >> 5, l = now & 31;
    T *const all = (T *)shim_room[shim_turn[now] ^= 1][w];
    memcpy(&all[l], &v, sizeof(T));
    __syncwarp();
    return f(all, l);
}
static void shim_same(uint32_t v, const char *what) {
    shim_all(v, [&](const uint32_t *a, int l) { if (a[l] != a[0]) { printf("FAIL: %s differs between the lanes of a wave\n", what); exit(1); } return 0; });
}
static bool __any(bool p) { return shim_all((int)p, [](const int *a, int) { int r = 0; for (int i = 0; i < 32; ++i) r |= a[i]; return r; }) != 0; }
#if GLA_GEN
static uint32_t __builtin_amdgcn_permlane16(uint32_t, uint32_t v, uint32_t lo, uint32_t hi, bool fi, bool) {
    if (!fi) { puts("FAIL: permlane16 reads lanes that may be off"); exit(1); }
    shim_same(lo, "a selector"); shim_same(hi, "a selector");
    return shim_all(v, [&](const uint32_t *a, int l) { const int k = l & 15; return a[(l & 16) + (((k < 8 ? lo : hi) >> 4*(k & 7)) & 15)]; });
}
static uint32_t __builtin_amdgcn_permlanex16(uint32_t, uint32_t v, uint32_t lo, uint32_t hi, bool fi, bool) {
    if (!fi) { puts("FAIL: permlanex16 reads lanes that may be off"); exit(1); }
    shim_same(lo, "a selector"); shim_same(hi, "a selector");
    return shim_all(v, [&](const uint32_t *a, int l) { const int k = l & 15; return a[((l & 16) ^ 16) + (((k < 8 ? lo : hi) >> 4*(k & 7)) & 15)]; });
}
static uint32_t __builtin_amdgcn_readfirstlane(uint32_t v) { shim_same(v, "a value said to be the same"); return v; }

#if GLA_GEN == 10               // each generation has its own instructions: another one does not compile
static int __builtin_amdgcn_sdot4(int a, int b, int c, bool) { for (int k = 0; k < 4; ++k) c += (int8_t)(a >> 8*k)*(int8_t)(b >> 8*k); return c; }
#else
static int __builtin_amdgcn_sudot4(bool sa, int a, bool sb, int b, int c, bool) {
    for (int k = 0; k < 4; ++k) c += (sa ? (int)(int8_t)(a >> 8*k) : (int)(uint8_t)(a >> 8*k))*(sb ? (int)(int8_t)(b >> 8*k) : (int)(uint8_t)(b >> 8*k));
    return c;
}
#endif
static uint32_t __builtin_amdgcn_perm(uint32_t hi, uint32_t lo, uint32_t sel) { return __byte_perm(lo, hi, (sel & 7) | (sel >> 4 & 0x70) | (sel >> 8 & 0x700) | (sel >> 12 & 0x7000)); }
template <typename H> static float __builtin_amdgcn_fdot2(H a, H b, float c, bool) { return c + (float)a[0]*(float)b[0] + (float)a[1]*(float)b[1]; }
#if GLA_GEN >= 11
struct shim_wm { char a[32], b[32]; float cf[8]; int ci[8]; };
// Lane l gets in c[j] the row A(l, j) by the column l % 16.  RDNA3 reads the 16 bytes (32 for halves) of rows and columns from the lanes
// 0..15 or from their copies in 16..31, which have to be the same; RDNA4 their halves k from the lanes 16*k + r.
template <typename X, typename E, typename C> static void shim_wmma(const void *a, const void *b, C *c, int ua = 0, int ub = 0) {     // ua, ub 255: unsigned bytes
    constexpr int K = 16, bytes = K*sizeof(E)/(GLA_GEN == 11 ? 1 : 2);
    shim_wm m = {}; memcpy(m.a, a, bytes); memcpy(m.b, b, bytes);
    shim_all(m, [&](const shim_wm *all, int l) {
        if (GLA_GEN == 11 && l < 16 && (memcmp(all[l].a, all[l + 16].a, bytes) || memcmp(all[l].b, all[l + 16].b, bytes))) { puts("FAIL: the halves of the wave differ before a WMMA of RDNA3"); exit(1); }
        const auto at = [&](bool B, int row, int k) { const int per = bytes/(int)sizeof(E); const shim_wm &s = all[row + (GLA_GEN == 11 ? 0 : 16*(k/per))]; return ((const E *)(B ? s.b : s.a))[GLA_GEN == 11 ? k : k % per]; };
        for (int j = 0; j < 8; ++j) {
            const int row = GLA_GEN == 11 ? 2*j + (l >> 4) : 8*(l >> 4) + j;
            for (int k = 0; k < K; ++k) { X x = (X)at(false, row, k), y = (X)at(true, l & 15, k); if (ua) x = (X)((int)x & 255); if (ub) y = (X)((int)y & 255); c[j] += x*y; }
        }
        return 0;
    });
}
#if GLA_GEN == 11
template <typename V, typename C> static C __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(bool sa, V a, bool sb, V b, C c, bool) { int o[8]; memcpy(o, &c, 32); shim_wmma<int, int8_t>(&a, &b, o, sa ? 0 : 255, sb ? 0 : 255); memcpy(&c, o, 32); return c; }
template <typename V, typename C> static C __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(V a, V b, C c) { float o[8]; memcpy(o, &c, 32); shim_wmma<float, _Float16>(&a, &b, o); memcpy(&c, o, 32); return c; }
#else
template <typename V, typename C> static C __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(bool sa, V a, bool sb, V b, C c, bool) { int o[8]; memcpy(o, &c, 32); shim_wmma<int, int8_t>(&a, &b, o, sa ? 0 : 255, sb ? 0 : 255); memcpy(&c, o, 32); return c; }
template <typename V, typename C> static C __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(V a, V b, C c) { float o[8]; memcpy(o, &c, 32); shim_wmma<float, _Float16>(&a, &b, o); memcpy(&c, o, 32); return c; }
#endif
#endif
#include "rocm/glimmer/prims.cuh"
#define __shfl_xor_sync(mask, v, o) gla_shfl_xor(v, o)
#define __cvta_generic_to_shared(p) gla_lds(p)
#else                           // GLA_GEN 0: a GeForce, for tests/test_glimmer_amd_pass.py
static uint32_t shim_at(const void *p) { return (uint32_t)((const char *)p - shim_smem); }
#define __cvta_generic_to_shared(p) shim_at(p)
static float __fmaf_rz(float a, float b, float c) {               // towards zero
    const double x = (double)a*b + c; const float r = (float)x;
    return fabs((double)r) > fabs(x) ? nextafterf(r, 0.0f) : r;
}
static void shim_cp16(uint32_t dst, const void *src) { memcpy(shim_smem + (int32_t)dst, src, 16); }
// mma m16n8: the four lanes of a row of A, of a column of B, bring 32 bytes of k.  T: type of a value, X: of the sum
template <typename TA, typename TB, typename X, typename F> static void shim_core(X (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, F f) {
    struct in { uint32_t a[4], b[2]; } v = {{a[0], a[1], a[2], a[3]}, {b0, b1}};
    shim_all(v, [&](const in *all, int l) {
        for (int j = 0; j < 4; ++j) for (int w = 0; w < 8; ++w) {
            const int row = (l >> 2) + 8*(j >> 1), col = 2*(l & 3) + (j & 1);
            const uint32_t x = all[4*(row & 7) + (w & 3)].a[2*(w >> 2) + (row >> 3)], y = all[4*col + (w & 3)].b[w >> 2];
            for (int k = 0; k < 4/(int)sizeof(TA); ++k) c[j] += f((TA)(x >> 8*k*sizeof(TA)))*f((TB)(y >> 8*k*sizeof(TB)));
        }
        return 0;
    });
}
template <typename A> static void shim_core8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) { const uint32_t a[4] = {a0, a1, a2, a3}; shim_core<A, int8_t>(c, a, b0, b1, [](auto v) { return (int)v; }); }
static void shim_core16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, bool bf) {
    const uint32_t a[4] = {a0, a1, a2, a3};
    if (bf) shim_core<uint16_t, uint16_t>(c, a, b0, b1, [](uint16_t v) { return __uint_as_float((uint32_t)v << 16); });
    else shim_core<uint16_t, uint16_t>(c, a, b0, b1, [](uint16_t v) { _Float16 h; memcpy(&h, &v, 2); return (float)h; });
}
// ldmatrix x4 of 8x8 halves: lane 8m + i gives the place of row i of matrix m
static void shim_ldmatrix(uint32_t (&r)[4], uint32_t at, bool trans) {
    shim_all(at, [&](const uint32_t *a, int l) {
        const auto e = [&](int m, int row, int col) { uint16_t v; memcpy(&v, shim_smem + (int32_t)a[8*m + row] + 2*col, 2); return (uint32_t)v; };
        for (int m = 0; m < 4; ++m) r[m] = trans ? e(m, 2*(l & 3), l >> 2) | e(m, 2*(l & 3) + 1, l >> 2) << 16 : e(m, l >> 2, 2*(l & 3)) | e(m, l >> 2, 2*(l & 3) + 1) << 16;
        return 0;
    });
}
#endif
#define __any_sync(mask, p) __any(p)
// kernel<<<blocks, threads, smem, st>>>(args), as tests/test_glimmer_amd.py writes it for a processor.  shim_jobs: processes that share the
// blocks of a launch, when what the kernels write is in shared memory (host_api.h).
#include <sys/wait.h>
#include <unistd.h>
static int shim_jobs = 1;
static dim3 gridDim;
template <typename F> static void shim_go(dim3 b, int threads, size_t smem, F f) {
    if (smem > (GLA_GEN ? sizeof shim_smem : 100u << 10)) { puts("FAIL: too much shared memory"); exit(1); }
    gridDim = b;
    const unsigned all = b.x*b.y*b.z, jobs = all < 4 ? 1 : std::min((unsigned)shim_jobs, all);
    const auto part = [&](unsigned j) {
        memset(shim_smem, 0x7F, sizeof shim_smem);
        for (unsigned i = j; i < all; i += jobs) { memset(shim_turn, 0, sizeof shim_turn); shim_launch(1, threads, [&] { blockIdx = dim3(i % b.x, i/b.x % b.y, i/b.x/b.y); f(); }); }
    };
    if (jobs == 1) return part(0);
    fflush(stdout);
    for (unsigned j = 0; j < jobs; ++j) if (fork() == 0) { part(j); fflush(stdout); _exit(0); }
    for (unsigned j = 0; j < jobs; ++j) { int s = 0; wait(&s); if (s) { printf("FAIL: a kernel stopped, %d\n", s); exit(1); } }
}
