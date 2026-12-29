// Low-bit GGUF weights (IQ1_M .. IQ4_XS, Q4_K, Q8_0, BF16) times a few activation rows, from the records of pack.h.
//
// Lane r of a warp owns row r: it reads its codes with aligned 16-byte loads, looks 8 weights up in shared memory, and
// multiplies them by the activations of every token at once (int8, one scale for 32 values, as ggml's Q8_1).  The work
// of a row never depends on the number of tokens, so a token gets the same bits alone or in a batch.
//
// The tables and block formats come from the MIT-licensed ggml.  Copyright (c) 2023-2026 The ggml authors, see licenses/.
// Fusing the activation of the experts with the quantization for the next product follows Strata 0.2.42 (MIT, Copyright
// (c) 2026 Niko1221 and the Strata contributors).  The records and the kernels are ours.
#pragma once
#include "put.cuh"
#include "pack.h"
#include "act.h"
#include <cuda_fp16.h>
#ifndef GGML_COMMON_IMPL_CUDA
#define GGML_COMMON_IMPL_CUDA
#endif
#ifndef GGML_COMMON_DECL_CUDA
#define GGML_COMMON_DECL_CUDA
#endif
#include "../mmq/ggml-common.h"

namespace m5iq {

#define IQ_BASE  0x4B400000            /* integer sums start here: read as a float they are 12582912 + sum */
#define IQ_BASEF 12582912.0f

template <int TY> struct tr;           // N: bits for 8 weights, IDX: bits of an index, SGN: bits of signs, LUT: bytes of the grid
template <> struct tr<M5R_IQ2_XXS> { enum { N = 15, IDX = 8,  SGN = 7, LUT = 2048, HALF = 0 }; };
template <> struct tr<M5R_IQ2_XS>  { enum { N = 16, IDX = 9,  SGN = 7, LUT = 4096, HALF = 1 }; };
template <> struct tr<M5R_IQ2_S>   { enum { N = 18, IDX = 10, SGN = 8, LUT = 8192, HALF = 1 }; };
template <> struct tr<M5R_IQ3_XXS> { enum { N = 23, IDX = 8,  SGN = 7, LUT = 1024, HALF = 0 }; };
template <> struct tr<M5R_IQ3_S>   { enum { N = 26, IDX = 9,  SGN = 8, LUT = 2048, HALF = 0 }; };
template <> struct tr<M5R_IQ1_M>   { enum { N = 12, IDX = 11, SGN = 0, LUT = 8192, HALF = 1 }; };
template <> struct tr<M5R_IQ1_S>   { enum { N = 11, IDX = 11, SGN = 0, LUT = 8192, HALF = 0 }; };
template <> struct tr<M5R_Q3_K>    { enum { N = 24, IDX = 0,  SGN = 0, LUT = 0,    SG = 0,    HALF = 1 }; };
template <> struct tr<M5R_IQ4_XS>  { enum { N = 32, IDX = 0,  SGN = 0, LUT = 0,    SG = 0,    HALF = 0 }; };
template <> struct tr<M5R_Q4_K>    { enum { N = 32, IDX = 0,  SGN = 0, LUT = 0,    SG = 0,    HALF = 0 }; };
template <> struct tr<M5R_Q5_K>    { enum { N = 40, IDX = 0,  SGN = 0, LUT = 0,    SG = 0,    HALF = 0 }; };
template <> struct tr<M5R_Q6_K>    { enum { N = 48, IDX = 0,  SGN = 0, LUT = 0,    SG = 0,    HALF = 1 }; };
template <> struct tr<M5R_Q8_0>    { enum { N = 64, IDX = 0,  SGN = 0, LUT = 0,    SG = 0,    HALF = 0 }; };
template <> struct tr<M5R_BF16>    { enum { N = 0,  IDX = 0,  SGN = 0, LUT = 0,    SG = 0,    HALF = 0 }; };

static __device__ constexpr int m5r_bytes_dev(int t) {
    return t == M5R_Q8_0 ? 272 : t == M5R_Q4_K ? 144 : t == M5R_Q5_K ? 176 : t == M5R_Q6_K ? 210 : t == M5R_IQ2_XXS ? 66 : t == M5R_IQ2_XS ? 74 : t == M5R_IQ3_XXS ? 98 : t == M5R_IQ3_S ? 110 : t == M5R_IQ2_S ? 82 : t == M5R_IQ4_XS ? 136 : t == M5R_IQ1_M ? 56 : t == M5R_IQ1_S ? 50 : t == M5R_Q3_K ? 110 : 512;
}
static __device__ constexpr bool with_min(int t) { return t == M5R_Q4_K || t == M5R_Q5_K; }      // an offset besides the scale
// 32 weights of Q5_K and Q6_K, 4 at a time: j = 0 .. 7
static __device__ __forceinline__ uint32_t q5(uint32_t lo, uint32_t hi, int j) { return ((lo >> 4*(j & 1)) & 0x0F0F0F0Fu) | ((hi >> j) & 0x01010101u) << 4; }
static __device__ __forceinline__ uint32_t q6(uint32_t lo, uint32_t hi, int j) { const uint32_t v = ((lo >> 4*(j & 1)) & 0x0F0F0F0Fu) | ((hi >> 2*(j & 3)) & 0x03030303u) << 4; return v | (v & 0x20202020u)*6u; }
#ifdef __HIP_PLATFORM_AMD__
static __device__ __forceinline__ int dp(uint32_t a, uint32_t b, int c) { return ds4_amd::dot4(a, b, c); }
static __device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { return ds4_amd::perm(a, b, s); }
// bits 0-3 -> bytes 0xFF where set: a bit goes to the bottom of each byte (24-bit product, one step), then times 255
static __device__ __forceinline__ uint32_t mask4(uint32_t s) { const uint32_t t = ((s & 15u)*0x00204081u) & 0x01010101u; return (t << 8) - t; }
#else
static __device__ __forceinline__ int dp(uint32_t a, uint32_t b, int c) { int r; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
static __device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { return __byte_perm(a, b, s); }
// bits 0-3 -> bytes 0xFF where set: spread to the top bit of each byte, then the selectors with bit 3 repeat it
static __device__ __forceinline__ uint32_t mask4(uint32_t s) { const uint32_t t = (s & 15u)*0x10204080u; uint32_t r; asm("prmt.b32 %0, %1, %1, 0xBA98;" : "=r"(r) : "r"(t)); return r; }
#endif

// The grid in shared memory.  On Radeon it is read where it is, in constant memory through the cache of the compute unit;
// IQ_LDS_TABLES copies it as on GeForce, to compare.
#if defined(__HIP_PLATFORM_AMD__) && !defined(IQ_LDS_TABLES)
template <int TY> static __device__ __forceinline__ void fill(uint8_t *, int, int) {}
template <int TY> static __device__ __forceinline__ const uint8_t *table(const uint8_t *) {
    if constexpr (TY == M5R_IQ3_XXS) return (const uint8_t *)iq3xxs_grid;
    else if constexpr (TY == M5R_IQ3_S) return (const uint8_t *)iq3s_grid;
    else if constexpr (TY == M5R_IQ1_M || TY == M5R_IQ1_S) return (const uint8_t *)iq1s_grid_gpu;
    else if constexpr (TY == M5R_IQ2_XXS) return (const uint8_t *)iq2xxs_grid;
    else if constexpr (TY == M5R_IQ2_XS) return (const uint8_t *)iq2xs_grid;
    else if constexpr (TY == M5R_IQ2_S) return (const uint8_t *)iq2s_grid;
    else return nullptr;
}
#else
template <int TY> static __device__ __forceinline__ const uint8_t *table(const uint8_t *lut) { return lut; }
template <int TY> static __device__ __forceinline__ void fill(uint8_t *lut, int id, int nt) {
    using t = tr<TY>;
    if constexpr (t::LUT != 0) {
        if constexpr (TY == M5R_IQ3_XXS || TY == M5R_IQ3_S || TY == M5R_IQ1_M || TY == M5R_IQ1_S) {
            const uint32_t *g = TY == M5R_IQ3_XXS ? iq3xxs_grid : TY == M5R_IQ3_S ? iq3s_grid : iq1s_grid_gpu;
            for (int i = id; i < t::LUT/16; i += nt) ((uint4 *)lut)[i] = make_uint4(g[4*i], g[4*i + 1], g[4*i + 2], g[4*i + 3]);
        } else {
            const uint64_t *g = TY == M5R_IQ2_XXS ? iq2xxs_grid : TY == M5R_IQ2_XS ? iq2xs_grid : iq2s_grid;
            for (int i = id; i < t::LUT/8; i += nt) ((uint64_t *)lut)[i] = g[i];
        }
    }
}
#endif

// The signs of 8 weights: 0xFF where negative, 0xFE when the magnitudes are odd.  With 7 bits the last sign makes the number of ones even.
template <int TY> static __device__ __forceinline__ uint2 signs(uint32_t k) {
    uint32_t h = k >> 4;
    if constexpr (tr<TY>::SGN == 7) h = (h & 7u) | (__popc(k & 127u) << 3);
    uint2 m = make_uint2(mask4(k), mask4(h));
    if constexpr (TY == M5R_IQ3_S) { m.x &= 0xFEFEFEFEu; m.y &= 0xFEFEFEFEu; }
    return m;
}

// The codes of a row of a record.
template <int N> struct words { uint32_t w[N + 1]; };
template <int N> static __device__ __forceinline__ void load(words<N> &x, const char *rec, int lane) {
    constexpr int F = N & ~3;
#pragma unroll
    for (int j = 0; j < F; j += 4) { const uint4 v = ((const uint4 *)(rec + j*128))[lane]; x.w[j] = v.x; x.w[j + 1] = v.y; x.w[j + 2] = v.z; x.w[j + 3] = v.w; }
    if (N & 2) { const uint2 v = ((const uint2 *)(rec + F*128))[lane]; x.w[F] = v.x; x.w[F + 1] = v.y; }
    if (N & 1) x.w[N - 1] = ((const uint32_t *)(rec + (N & ~1)*128))[lane];
    x.w[N] = 0;
}
// bits [at - up, ..) of the row: the number at bit `at` lands at bit `up`
template <int N> static __device__ __forceinline__ uint32_t code(const words<N> &x, int at, int up) {
    if (at < up) return x.w[0] << (up - at);
    const int p = at - up, j = p >> 5, r = p & 31;
    return r + N + up <= 32 || j + 1 >= N + 1 ? x.w[j] >> r : __funnelshift_rc(x.w[j], x.w[j + 1], r);
}

// 1 + 2*n for a 4-bit n, exact and without a conversion: (1 + n/16)*32 - 31
static __device__ __forceinline__ float odd4(uint32_t bits19) { return fmaf(32.0f, __uint_as_float((bits19 & 0x780000u) | 0x3F800000u), -31.0f); }

struct cols_t { const int8_t *q; const float2 *s; };       // activations of a token: 32 values share s = (d, d*sum of the 32)
static __device__ __forceinline__ uint4 vals(const cols_t *c, int cb, int i, int k) { return ((const uint4 *)(c[k].q + cb*256))[i]; }      // 16 values of token k
static __device__ __forceinline__ float2 scale(const cols_t *c, int cb, int b, int k) { return c[k].s[cb*8 + b]; }
// The same for N tokens side by side, 16 values of each in turn: one address instead of 2*N.
template <int N> struct woven { const uint4 *q; const float2 *s; };
template <int N> static __device__ __forceinline__ uint4 vals(const woven<N> &c, int cb, int i, int k) { return c.q[(cb*16 + i)*N + k]; }
template <int N> static __device__ __forceinline__ float2 scale(const woven<N> &c, int cb, int b, int k) { return c.s[(cb*8 + b)*N + k]; }

// A row (lane) of a record in registers.  Loading comes first: the wait for the card's memory is paid once.
template <int TY> struct rec_t { words<(tr<TY>::N >= 48 ? tr<TY>::N/2 : tr<TY>::N)> x; uint4 st; uint2 sc; float d, dmin; const uint4 *more; };
// The scales first: the first weights can then be worked on while the last ones are on their way.
template <int TY> static __device__ __forceinline__ void fetch(rec_t<TY> &R, const char *rec, int lane) {
    using t = tr<TY>;
    constexpr int N = t::N;
    const char *const tail = rec + N*128;
#ifndef IQ_TAIL_LAST
    if constexpr (TY == M5R_IQ2_XS || TY == M5R_IQ2_S) { R.sc = ((const uint2 *)tail)[lane]; R.d = __half2float(((const half *)(tail + 256))[lane])*0.125f; }
    else if constexpr (TY == M5R_IQ1_M || TY == M5R_IQ4_XS) { R.sc.x = ((const uint32_t *)tail)[lane]; R.sc.y = ((const uint16_t *)(tail + 128))[lane]; R.d = __half2float(((const half *)(tail + 192))[lane])*(TY == M5R_IQ1_M ? 0.125f : 1.0f); }
    else if constexpr (TY == M5R_Q6_K) { R.st = ((const uint4 *)tail)[lane]; R.d = __half2float(((const half *)(tail + 512))[lane]); }
    else if constexpr (with_min(TY)) { R.st = ((const uint4 *)tail)[lane]; const half2 h = *(const half2 *)&R.st.x; R.d = __low2float(h); R.dmin = __high2float(h); }
    else if constexpr (TY == M5R_Q8_0) { R.st = ((const uint4 *)tail)[lane]; R.d = 1.0f; }
    else if constexpr (TY == M5R_Q3_K) { R.sc = ((const uint2 *)tail)[lane]; R.st.x = ((const uint32_t *)(tail + 256))[lane]; R.d = __half2float(((const half *)(tail + 384))[lane]); }
    else { R.sc.x = ((const uint32_t *)tail)[lane]; R.d = __half2float(((const half *)(tail + 128))[lane])*(TY == M5R_IQ3_S ? 1.0f : TY == M5R_IQ2_XXS || TY == M5R_IQ1_S ? 0.125f : 0.25f); }
#endif
    if constexpr (N == 32) {
#pragma unroll
        for (int b = 0; b < 8; ++b) { const uint4 v = ((const uint4 *)(rec + b*512))[lane]; R.x.w[4*b] = v.x; R.x.w[4*b + 1] = v.y; R.x.w[4*b + 2] = v.z; R.x.w[4*b + 3] = v.w; }
    } else if constexpr (N == 64) {                          // the first half; mul() asks for the second one while it works
#pragma unroll
        for (int b = 0; b < 8; ++b) { const uint4 v = ((const uint4 *)(rec + b*512))[lane]; R.x.w[4*b] = v.x; R.x.w[4*b + 1] = v.y; R.x.w[4*b + 2] = v.z; R.x.w[4*b + 3] = v.w; }
        R.more = (const uint4 *)(rec + 4096) + lane;
    } else if constexpr (N == 48) {
        load<24>(R.x, rec, lane);
        R.more = (const uint4 *)(rec + 3072) + lane;
    } else load(R.x, rec, lane);
#ifdef IQ_TAIL_LAST
    if constexpr (TY == M5R_IQ2_XS || TY == M5R_IQ2_S) { R.sc = ((const uint2 *)tail)[lane]; R.d = __half2float(((const half *)(tail + 256))[lane])*0.125f; }
    else if constexpr (TY == M5R_IQ1_M || TY == M5R_IQ4_XS) { R.sc.x = ((const uint32_t *)tail)[lane]; R.sc.y = ((const uint16_t *)(tail + 128))[lane]; R.d = __half2float(((const half *)(tail + 192))[lane])*(TY == M5R_IQ1_M ? 0.125f : 1.0f); }
    else if constexpr (TY == M5R_Q6_K) { R.st = ((const uint4 *)tail)[lane]; R.d = __half2float(((const half *)(tail + 512))[lane]); }
    else if constexpr (with_min(TY)) { R.st = ((const uint4 *)tail)[lane]; const half2 h = *(const half2 *)&R.st.x; R.d = __low2float(h); R.dmin = __high2float(h); }
    else if constexpr (TY == M5R_Q8_0) { R.st = ((const uint4 *)tail)[lane]; R.d = 1.0f; }
    else if constexpr (TY == M5R_Q3_K) { R.sc = ((const uint2 *)tail)[lane]; R.st.x = ((const uint32_t *)(tail + 256))[lane]; R.d = __half2float(((const half *)(tail + 384))[lane]); }
    else { R.sc.x = ((const uint32_t *)tail)[lane]; R.d = __half2float(((const half *)(tail + 128))[lane])*(TY == M5R_IQ3_S ? 1.0f : TY == M5R_IQ2_XXS || TY == M5R_IQ1_S ? 0.125f : 0.25f); }
#endif
}

// The compiler for Radeon reads all the activations first, and those of several tokens do not fit the registers: it kept them in
// the memory of the card.  Here the sums so far are done, and nothing of what follows is read yet.
#ifdef __HIP_PLATFORM_AMD__
#ifndef IQ_APART
#define IQ_APART(NC) ((NC) >= 3 ? 1 : (NC) == 2 ? 2 : 4)    // groups of 32 weights whose activations may be read together
#endif
#ifdef __HIP_DEVICE_COMPILE__
#define IQ_SO_FAR(sum) __asm__ volatile("" : "+v"(sum) : : "memory")
#else
#define IQ_SO_FAR(sum)
#endif
#endif
// acc[c] += the 256 weights of a row times the 256 activations at c.q
// `half` runs in the middle: it asks for the next record
#ifndef IQ_ASK_AT
#define IQ_ASK_AT 5
#endif
struct nothing { __device__ __forceinline__ void operator()() const {} };
// More than 4 tokens: their activations are read by halves, after the weights they share, so that 8 fit the registers.
template <int TY, int NC, class C, class F = nothing>
static __device__ __forceinline__ void mul(float (&acc)[NC], rec_t<TY> &R, const C &c, int cb, const uint8_t *lut, F half = F()) {
    using t = tr<TY>;
    lut = table<TY>(lut);
    constexpr int N = t::N, G = NC > 4 ? (NC + 1)/2 : NC;
    auto &x = R.x;
    const uint2 sc = R.sc; const uint4 st = R.st; const float d = R.d, dmin = R.dmin;
    float sum[NC];
#pragma unroll
    for (int k = 0; k < NC; ++k) sum[k] = 0.0f;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        if (b == IQ_ASK_AT) half();
        if constexpr (N == 64) if (b == 4) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { const uint4 v = R.more[j*32]; x.w[4*j] = v.x; x.w[4*j + 1] = v.y; x.w[4*j + 2] = v.z; x.w[4*j + 3] = v.w; }
        }
        if constexpr (N == 48) if (b == 4) {
#pragma unroll
            for (int j = 0; j < 6; ++j) { const uint4 v = R.more[j*32]; x.w[4*j] = v.x; x.w[4*j + 1] = v.y; x.w[4*j + 2] = v.z; x.w[4*j + 3] = v.w; }
        }
        int s0[NC], s1[NC];
#pragma unroll
        for (int k = 0; k < NC; ++k) s0[k] = s1[k] = IQ_BASE;
#pragma unroll
        for (int h = 0; h < 2; ++h) {                                // 16 weights
            uint4 a[G];
#pragma unroll
            for (int k = 0; k < G; ++k) a[k] = vals(c, cb, 2*b + h, k);
            uint4 v, m = make_uint4(0, 0, 0, 0);
            if constexpr (N == 64) { const uint32_t *const w = x.w + 4*((2*b + h) & 7); v = make_uint4(w[0], w[1], w[2], w[3]); }
            else if constexpr (TY == M5R_Q5_K) { const uint32_t *const w = x.w + 4*b + 2*h, z = x.w[32 + b]; v = make_uint4(q5(w[0], z, 4*h), q5(w[0], z, 4*h + 1), q5(w[1], z, 4*h + 2), q5(w[1], z, 4*h + 3)); }
            else if constexpr (TY == M5R_Q6_K) { const uint32_t *const w = x.w + 4*(b & 3) + 2*h, z = x.w[16 + 2*(b & 3) + h]; v = make_uint4(q6(w[0], z, 0), q6(w[0], z, 1), q6(w[1], z, 2), q6(w[1], z, 3)); }
            else if constexpr (N == 32) {
                static_assert(N != 32 || t::LUT == 0, "");
                const uint2 w = make_uint2(x.w[4*b + 2*h], x.w[4*b + 2*h + 1]);
                if constexpr (TY == M5R_Q4_K) v = make_uint4(w.x & 0x0F0F0F0Fu, (w.x >> 4) & 0x0F0F0F0Fu, w.y & 0x0F0F0F0Fu, (w.y >> 4) & 0x0F0F0F0Fu);
                else {
                    // -127 -104 -83 -65 | -49 -35 -22 -10 | 1 13 25 38 | 53 69 89 113
                    const auto nl = [](uint32_t n) {
                        const uint32_t i = n & 0x7777u, hi = prmt(0x0000FF00u, 0u, (n >> 3) & 0x1111u);
                        return (prmt(0xBFAD9881u, 0xF6EADDCFu, i) & ~hi) | (prmt(0x26190D01u, 0x71594535u, i) & hi);
                    };
                    v = make_uint4(nl(w.x), nl(w.x >> 16), nl(w.y), nl(w.y >> 16));
                }
            } else if constexpr (TY == M5R_Q3_K) {                   // low bits - 4 where the high bit is not set
                const uint32_t lo = x.w[3*b + h], hi = x.w[3*b + 2] >> 4*h;
                const auto q3 = [&](int j) { return ((lo >> 2*j) & 0x03030303u) | ((hi >> j) & 0x01010101u)*0xFCu; };
                v = make_uint4(q3(0), q3(1), q3(2), q3(3));
            } else {
#pragma unroll
                for (int e = 0; e < 2; ++e) {                        // 8 weights
                    const int at = N*(4*b + 2*h + e);
                    uint2 g, f = make_uint2(0, 0);
                    if constexpr (TY == M5R_IQ1_S) {
                        const uint32_t k = code<N>(x, at, 2), u = *(const uint32_t *)(lut + (k & 0x1FFCu));
                        g = make_uint2((u & 0x0F0F0F0Fu) << 3, (u >> 1) & 0x78787878u);
                        f.x = f.y = 0xF7F7F7F7u + ((sc.x >> (24 + b)) & 1 ? 0u : 0x02020202u);
                    } else if constexpr (TY == M5R_IQ1_M) {
                        const uint32_t k = code<N>(x, at, 2), u = *(const uint32_t *)(lut + (k & 0x1FFCu));
                        g = make_uint2((u & 0x0F0F0F0Fu) << 3, (u >> 1) & 0x78787878u);
                        f.x = f.y = (k & 0x2000u) ? 0xF7F7F7F7u : 0xF9F9F9F9u;   // the values are 8*(0, 1, 2) - 9 or - 7
                    } else if constexpr (N < 20) {
                        const uint32_t k = code<N>(x, at, 3);
                        g = *(const uint2 *)(lut + (k & (((1u << t::IDX) - 1) << 3)));
                        f = signs<TY>(k >> (t::IDX + 3));
                    } else {
                        const uint32_t k = code<N>(x, at, 2);
                        g = make_uint2(*(const uint32_t *)(lut + (k & (((1u << t::IDX) - 1) << 2))), *(const uint32_t *)(lut + ((k >> t::IDX) & (((1u << t::IDX) - 1) << 2))));
                        f = signs<TY>(k >> (2*t::IDX + 2));
                    }
                    if constexpr (TY != M5R_IQ1_M && TY != M5R_IQ1_S) {
                        g.x ^= f.x; g.y ^= f.y;
                        if constexpr (TY != M5R_IQ3_S) { g.x += f.x & 0x01010101u; g.y += f.y & 0x01010101u; }
                    }
                    if (e == 0) { v.x = g.x; v.y = g.y; m.x = f.x; } else { v.z = g.x; v.w = g.y; m.y = f.x; }
                }
            }
#pragma unroll
            for (int k = 0; k < NC; ++k) {
                int &s = t::HALF && h ? s1[k] : s0[k];
                const uint4 y = k < G ? a[k % G] : vals(c, cb, 2*b + h, k);
                s = dp(v.x, y.x, s); s = dp(v.y, y.y, s); s = dp(v.z, y.z, s); s = dp(v.w, y.w, s);
                if constexpr (TY == M5R_IQ1_M || TY == M5R_IQ1_S) { s = dp(m.x, y.x, s); s = dp(m.x, y.y, s); s = dp(m.y, y.z, s); s = dp(m.y, y.w, s); }
            }
        }
        float f0, f1 = 0.0f;
        if constexpr (TY == M5R_IQ2_XS || TY == M5R_IQ2_S) {
            const uint32_t w = b < 4 ? sc.x : sc.y; const int p = 8*(b & 3);
            f0 = odd4(p < 19 ? w << (19 - p) : w >> (p - 19)); f1 = odd4(p + 4 < 19 ? w << (15 - p) : w >> (p - 15));
        } else if constexpr (TY == M5R_IQ1_M) {
            const uint32_t w = b < 5 ? sc.x >> 6*b : __funnelshift_rc(sc.x, sc.y, 6*b & 31);
            const uint32_t u = b == 5 ? __funnelshift_rc(sc.x, sc.y, 30) : b > 5 ? sc.y >> (6*b - 32) : w;
            f0 = odd4((u & 7) << 19); f1 = odd4((u & 0x38) << 16);
        } else if constexpr (TY == M5R_IQ1_S) {
            f0 = odd4(((sc.x >> 3*b) & 7) << 19);
        } else if constexpr (TY == M5R_Q3_K) {                       // two numbers of 6 bits, less 32
            const uint32_t u = b < 2 ? sc.x >> 12*b : b == 2 ? __funnelshift_rc(sc.x, sc.y, 24) : b < 5 ? sc.y >> (12*b - 32) : b == 5 ? __funnelshift_rc(sc.y, st.x, 28) : st.x >> (12*b - 64);
            f0 = fmaf(64.0f, __uint_as_float((u & 63) << 17 | 0x3F800000u), -96.0f); f1 = fmaf(64.0f, __uint_as_float((u & 0xFC0) << 11 | 0x3F800000u), -96.0f);
        } else if constexpr (TY == M5R_Q6_K) {                       // two int8
            const uint32_t w = b < 2 ? st.x : b < 4 ? st.y : b < 6 ? st.z : st.w; const int p = 16*(b & 1);
            f0 = (float)((int)(w << (24 - p)) >> 24); f1 = (float)((int)(w << (16 - p)) >> 24);
        } else if constexpr (TY == M5R_IQ4_XS || with_min(TY)) {
            const uint32_t lo = with_min(TY) ? st.y : sc.x, hi = with_min(TY) ? st.w & 0xFFFFu : sc.y;
            const uint32_t u = b < 5 ? lo >> 6*b : b == 5 ? __funnelshift_rc(lo, hi, 30) : hi >> (6*b - 32);
            const float z = __uint_as_float((u & 63) << 17 | 0x3F800000u);             // 1 + n/64
            f0 = fmaf(64.0f, z, TY == M5R_IQ4_XS ? -96.0f : -64.0f);
            if constexpr (with_min(TY)) {
                const uint32_t l2 = st.z, h2 = st.w >> 16, y = b < 5 ? l2 >> 6*b : b == 5 ? __funnelshift_rc(l2, h2, 30) : h2 >> (6*b - 32);
                f1 = fmaf(64.0f, __uint_as_float((y & 63) << 17 | 0x3F800000u), -64.0f);
            }
        } else if constexpr (TY == M5R_Q8_0) {
            const uint32_t w = b < 2 ? st.x : b < 4 ? st.y : b < 6 ? st.z : st.w;
            const half2 h = *(const half2 *)&w; f0 = b & 1 ? __high2float(h) : __low2float(h);
        } else f0 = odd4(4*b < 19 ? sc.x << (19 - 4*b) : sc.x >> (4*b - 19));
#pragma unroll
        for (int k = 0; k < NC; ++k) {
            const float2 y = scale(c, cb, b, k);
            float u = (__int_as_float(s0[k]) - IQ_BASEF)*f0;
            if constexpr (t::HALF) u = fmaf(__int_as_float(s1[k]) - IQ_BASEF, f1, u);
            if constexpr (with_min(TY)) sum[k] = fmaf(-dmin*f1, y.y, fmaf(d*y.x, u, sum[k]));
            else sum[k] = fmaf(y.x, u, sum[k]);
        }
#ifdef __HIP_PLATFORM_AMD__
        if (b < 7 && (b + 1) % IQ_APART(NC) == 0)
#pragma unroll
            for (int k = 0; k < NC; ++k) IQ_SO_FAR(sum[k]);
#endif
    }
#pragma unroll
    for (int k = 0; k < NC; ++k) acc[k] = with_min(TY) ? acc[k] + sum[k] : fmaf(d, sum[k], acc[k]);
}

// Activations -> int8 with one scale for 32 values.  A lane has 4 values, 8 lanes a scale.
static __global__ void quantize(const float *__restrict__ x, int8_t *__restrict__ q, float2 *__restrict__ s, int n4) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = ((const float4 *)x)[i];
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int o = 4; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    const float d = m*(1.0f/127.0f), r = m > 0.0f ? 127.0f/m : 0.0f;
    const int a = __float2int_rn(v.x*r), b = __float2int_rn(v.y*r), c = __float2int_rn(v.z*r), e = __float2int_rn(v.w*r);
    ((uint32_t *)q)[i] = (a & 255) | (b & 255) << 8 | (c & 255) << 16 | (uint32_t)e << 24;
    int t = a + b + c + e;
    for (int o = 4; o; o >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, o);
    if ((i & 7) == 0) s[i >> 3] = make_float2(d, d*(float)t);
}

// ---- Dense matrices with the same input -----------------------------------------------------------------------------
// A block has one warp for each record of a row, or several rows of tiles when there are few, and adds the warps up in
// a fixed order.  It copies the activations of its tokens to shared memory first: with one record per warp the kernel
// waits for the card's memory once, and most of these products are too small to hide that wait.
// x, slot: its input, as floats and as int8 at `slot` slots of the buffers.
struct part { const char *w; float *out; int type, rows; const float *x; int slot; };
#define IQ_SLOT 65536                  /* bytes of a slot: four tokens of at most 16384 values */
#define IQ_F32 0
// The router is the first matrix, in floats, and the second one projects the input of the experts (`cols` values).  Their blocks count
// the rows they have written; `order` waits for all of them on the other stream, picks the experts, turns their input into int8 and tells the host.
struct route { const float *bias, *logits; float *w; int *idx, *count, *host; int K, bias_logit; float scale; const float *latent; int8_t *q; float2 *s; int cols; int8_t *hq; float2 *hs; };
// warps: per tile.  tiles: side by side in a block, which takes `steps` rows of them, over all the matrices.  f32, bf: blocks of floats and BF16.
// near: activations in shared memory, `lut` bytes after its start.  act: squared ReLU of the results, as int8 in slot `act`, when not negative.
struct dense_args { part p[8]; int np, nrec, warps, tiles, steps, f32, bf, T, cols, lut, near, act; float clamp; int8_t *q; float2 *s; int *count; };
#define IQ_BF16_ROWS 8                 /* of a block */
#define IQ_F32_ROWS 4

// Asks for a record without waiting for it: a word in each sector of 32 bytes, 32 sectors at a time.
template <int RB> struct ahead { uint32_t v[(RB + 1023)/1024]; };
#ifdef __HIP_PLATFORM_AMD__
// A load does not stop a wave before its value is used, and the compiler already puts the loads of a record first: nothing to ask.
template <int RB> static __device__ __forceinline__ void ask(ahead<RB> &, const char *, int) {}
template <int RB> static __device__ __forceinline__ void asked(const ahead<RB> &) {}
#else
template <int RB> static __device__ __forceinline__ void ask(ahead<RB> &h, const char *rec, int lane) {
#pragma unroll
#ifndef IQ_TAIL_LAST
    for (int j = 0, i = (RB - 1)/1024; j < (RB + 1023)/1024; ++j, i = j - 1) asm volatile("ld.global.u32 %0, [%1];" : "=r"(h.v[i]) : "l"(rec + min(i*1024 + lane*32, RB - 4)));
#else
    for (int i = 0; i < (RB + 1023)/1024; ++i) asm volatile("ld.global.u32 %0, [%1];" : "=r"(h.v[i]) : "l"(rec + min(i*1024 + lane*32, RB - 4)));
#endif
}
template <int RB> static __device__ __forceinline__ void asked(const ahead<RB> &h) {
#pragma unroll
    for (int i = 0; i < (RB + 1023)/1024; ++i) asm volatile("" : : "r"(h.v[i]));
}
#endif

static __device__ __forceinline__ float act(float x, float c) { if (c > 0.0f) x = c*tanhf(x/c); return x > 0.0f ? x*x : 0.0f; }

// Tiles [tile, end) of one matrix, a.tiles at a time.
template <int TY, int NC, class C>
static __device__ __forceinline__ void dense_rows(const dense_args &a, const part &p, int tile, int end, int col0, const C &c, uint8_t *smem, float *f) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, me = warp % a.warps;
    constexpr int RB = 32*m5r_bytes_dev(TY);
    tile += warp/a.warps;
    const int64_t row_bytes = (int64_t)a.nrec*RB;
#ifdef IQ_FAKE
    const char *w = p.w + (tile % 24)*row_bytes + me*RB;
#else
    const char *w = p.w + tile*row_bytes + me*RB;
#endif
    ahead<RB> h;
    if (tile < end) ask<RB>(h, w, lane);
    fill<TY>(smem, threadIdx.x, blockDim.x);
    __syncthreads();
    for (;; tile += a.tiles) {
        float acc[NC];
#pragma unroll
        for (int k = 0; k < NC; ++k) acc[k] = 0.0f;
        if (tile < end) for (int r = me;;) {
            rec_t<TY> R;
            fetch<TY>(R, w, lane);
            asked<RB>(h);
            const bool more = r + a.warps < a.nrec;
            w += more ? (int64_t)a.warps*RB : (a.tiles - 1)*row_bytes + (int64_t)(a.nrec - (r - me))*RB;
            const bool next = more || tile + a.tiles < end;
            mul<TY, NC>(acc, R, c, r, smem, [&]() { if (next) ask<RB>(h, w, lane); });
            if (!more) break;
            r += a.warps;
        }
#pragma unroll
        for (int k = 0; k < NC; ++k) f[k*blockDim.x + threadIdx.x] = acc[k];
        __syncthreads();
        if (!me && tile < end) {
#pragma unroll
            for (int k = 0; k < NC; ++k) for (int i = 1; i < a.warps; ++i) acc[k] += f[k*blockDim.x + threadIdx.x + 32*i];
#pragma unroll
            for (int k = 0; k < NC; ++k) if (col0 + k < a.T) {
                const int64_t at = (int64_t)(col0 + k)*p.rows + tile*32 + lane;
                if (a.act < 0) { p.out[at] = acc[k]; continue; }
                const float v = act(acc[k], a.clamp);
                float m = v;
#pragma unroll
                for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
                const float r = m > 0.0f ? 127.0f/m : 0.0f, d = m*(1.0f/127.0f);
                int n = __float2int_rn(v*r);
                a.q[(int64_t)a.act*IQ_SLOT + at] = (int8_t)n;
#pragma unroll
                for (int o = 16; o; o >>= 1) n += __shfl_xor_sync(0xFFFFFFFFu, n, o);
                if (lane == 0) a.s[(int64_t)a.act*(IQ_SLOT/32) + (at >> 5)] = make_float2(d, d*(float)n);
            }
        }
        if (tile - warp/a.warps + a.tiles >= end) break;
        __syncthreads();
    }
    asked<RB>(h);
}

// BF16, few rows: a warp keeps its activations in registers, a lane has 8 columns, and the rows of the block follow.
template <int NC>
static __device__ __forceinline__ void dense_bf16(const dense_args &a, const part &p, int group, int col0, uint8_t *smem) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5, first = group*IQ_BF16_ROWS;
    const int tile = first & ~31, lanes = min(32, p.rows - tile);    // the last tile may be short
    const uint4 *const w = (const uint4 *)(p.w + (int64_t)tile*a.cols*2) + (first - tile);
    float acc[IQ_BF16_ROWS][NC];
#pragma unroll
    for (int i = 0; i < IQ_BF16_ROWS; ++i)
#pragma unroll
        for (int k = 0; k < NC; ++k) acc[i][k] = 0.0f;
    for (int r = warp; r < a.nrec; r += nw) {
        uint4 v[IQ_BF16_ROWS]; float4 y[NC][2];
#pragma unroll
        for (int k = 0; k < NC; ++k) { const float4 *const z = (const float4 *)(p.x + (int64_t)min(col0 + k, a.T - 1)*a.cols) + r*64 + 2*lane; y[k][0] = z[0]; y[k][1] = z[1]; }
#pragma unroll
        for (int i = 0; i < IQ_BF16_ROWS; ++i) v[i] = w[(r*32 + lane)*lanes + min(i, p.rows - 1 - first)];
#pragma unroll
        for (int i = 0; i < IQ_BF16_ROWS; ++i)
#pragma unroll
            for (int k = 0; k < NC; ++k)
                acc[i][k] = fmaf(__uint_as_float(v[i].x << 16), y[k][0].x, fmaf(__uint_as_float(v[i].x & 0xFFFF0000u), y[k][0].y, fmaf(__uint_as_float(v[i].y << 16), y[k][0].z, fmaf(__uint_as_float(v[i].y & 0xFFFF0000u), y[k][0].w,
                            fmaf(__uint_as_float(v[i].z << 16), y[k][1].x, fmaf(__uint_as_float(v[i].z & 0xFFFF0000u), y[k][1].y, fmaf(__uint_as_float(v[i].w << 16), y[k][1].z, fmaf(__uint_as_float(v[i].w & 0xFFFF0000u), y[k][1].w, acc[i][k]))))))));
    }
    float *const f = (float *)smem;
#pragma unroll
    for (int i = 0; i < IQ_BF16_ROWS; ++i)
#pragma unroll
        for (int k = 0; k < NC; ++k) {
            float v = acc[i][k];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (lane == 0) f[(i*NC + k)*nw + warp] = v;
        }
    __syncthreads();
    const int i = threadIdx.x/NC, k = threadIdx.x % NC;
    if (i >= IQ_BF16_ROWS || first + i >= p.rows || col0 + k >= a.T) return;
    float v = f[(i*NC + k)*nw];
    for (int j = 1; j < nw; ++j) v += f[(i*NC + k)*nw + j];
    p.out[(int64_t)(col0 + k)*p.rows + first + i] = v;
}

// Floats: IQ_F32_ROWS rows.
template <int NC>
static __device__ __forceinline__ void dense_f32(const dense_args &a, const part &p, int first, uint8_t *smem) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    constexpr int H = IQ_F32_ROWS;
    float *const f = (float *)smem;
    {
        const float4 *const w = (const float4 *)p.w + (int64_t)first*(a.cols/4);
        float acc[H][NC];
#pragma unroll
        for (int i = 0; i < H; ++i)
#pragma unroll
            for (int k = 0; k < NC; ++k) acc[i][k] = 0.0f;
        for (int r = warp; r < a.nrec; r += nw) {
            float4 v[H][2], y[NC][2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int k = 0; k < NC; ++k) y[k][j] = ((const float4 *)(p.x + (int64_t)k*a.cols))[r*64 + 2*lane + j];
#pragma unroll
                for (int i = 0; i < H; ++i) v[i][j] = w[i*(a.cols/4) + r*64 + 2*lane + j];
            }
#pragma unroll
            for (int i = 0; i < H; ++i)
#pragma unroll
                for (int k = 0; k < NC; ++k)
#pragma unroll
                    for (int j = 0; j < 2; ++j) acc[i][k] = fmaf(v[i][j].x, y[k][j].x, fmaf(v[i][j].y, y[k][j].y, fmaf(v[i][j].z, y[k][j].z, fmaf(v[i][j].w, y[k][j].w, acc[i][k]))));
        }
#pragma unroll
        for (int i = 0; i < H; ++i)
#pragma unroll
            for (int k = 0; k < NC; ++k) {
                float v = acc[i][k];
#pragma unroll
                for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
                if (lane == 0) f[(i*NC + k)*nw + warp] = v;
            }
    }
    __syncthreads();
    const int i = threadIdx.x/NC, k = threadIdx.x % NC;
    if (i < IQ_F32_ROWS && first + i < p.rows) {
        float v = f[(i*NC + k)*nw];
        for (int j = 1; j < nw; ++j) v += f[(i*NC + k)*nw + j];
        p.out[(int64_t)k*p.rows + first + i] = v;
    }
}

// The K best of 512 scores and their weights, one warp for each token: same picks and same ties as moe_router_warp512_kernel.
static __device__ __forceinline__ void pick(const route &r, const float *logits, int t, uint8_t *smem) {
    const int lane = threadIdx.x & 31;
    const auto log_sigmoid = [](float x) { return x >= 0.0f ? -log1pf(expf(-x)) : (x - log1pf(expf(x))); };
    int *const picked = (int *)smem + t*16;
    const volatile float *const l = logits + t*512;
    float sc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) { const float v = l[lane + i*32]; sc[i] = (r.bias_logit ? v : 1.0f/(1.0f + expf(-v))) + r.bias[lane + i*32]; }
    for (int k = 0; k < r.K; ++k) {
        float best = sc[0]; int e = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) if (sc[i] > best) { best = sc[i]; e = lane + i*32; }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float b = __shfl_xor_sync(0xFFFFFFFFu, best, o); const int j = __shfl_xor_sync(0xFFFFFFFFu, e, o);
            if (b > best || (b == best && j < e)) { best = b; e = j; }
        }
        if (lane == 0) picked[k] = e;
        if ((e & 31) == lane)
#pragma unroll
            for (int i = 0; i < 16; ++i) if (i == e >> 5) sc[i] = -3.402823466e+38f;
    }
    if (lane) return;
    float ls[16], top = -3.402823466e+38f, sum = 0.0f;
    for (int k = 0; k < r.K; ++k) { ls[k] = log_sigmoid(l[picked[k]]); if (ls[k] > top) top = ls[k]; }
    for (int k = 0; k < r.K; ++k) { ls[k] = expf(ls[k] - top); sum += ls[k]; }
    const float f = sum > 0.0f ? r.scale/sum : 0.0f;
    for (int k = 0; k < r.K; ++k) { r.idx[t*r.K + k] = picked[k]; r.w[t*r.K + k] = ls[k]*f; r.host[1 + t*r.K + k] = picked[k]; }
}

#ifndef IQ_LB
#define IQ_LB 2                        /* blocks in flight on a multiprocessor: bounds the registers */
#endif
// BF16 blocks, then blocks of tiles.
template <int NC>
static __device__ __forceinline__ void dense_block(const dense_args &a, int col0, uint8_t *smem) {
    const int block = blockIdx.x - a.f32;
    if (block < a.bf) {
        int g = block, i = 0;
        for (;; ++i) if (a.p[i].type == M5R_BF16) { const int n = (a.p[i].rows + IQ_BF16_ROWS - 1)/IQ_BF16_ROWS; if (g < n) break; g -= n; }
        dense_bf16<NC>(a, a.p[i], g, col0, smem);
        return;
    }
    cols_t c[NC];
    int slot = -1;
    const auto bring = [&](int from) {                       // the activations of a matrix
        if (from == slot) return;
        slot = from;
        const int8_t *const aq = a.q + (int64_t)from*IQ_SLOT; const float2 *const as = a.s + (int64_t)from*(IQ_SLOT/32);
        if (a.near) {
            int8_t *const nq = (int8_t *)(smem + a.lut); float2 *const ns = (float2 *)(nq + NC*a.cols);
#pragma unroll
            for (int k = 0; k < NC; ++k) {
                const int64_t t = min(col0 + k, a.T - 1);
                const uint4 *const q = (const uint4 *)(aq + t*a.cols), *const sc = (const uint4 *)(as + t*(a.cols/32));
                for (int i = threadIdx.x; i < a.cols/16; i += blockDim.x) ((uint4 *)(nq + k*a.cols))[i] = q[i];
                for (int i = threadIdx.x; i < a.cols/64; i += blockDim.x) ((uint4 *)(ns + k*(a.cols/32)))[i] = sc[i];
                c[k] = {nq + k*a.cols, ns + k*(a.cols/32)};
            }
        } else
#pragma unroll
            for (int k = 0; k < NC; ++k) { const int64_t t = min(col0 + k, a.T - 1); c[k] = {aq + t*a.cols, as + t*(a.cols/32)}; }
    };
    float *const f = (float *)(smem + a.lut + (a.near ? NC*(a.cols + a.cols/4) : 0));
    int lo = (block - a.bf)*a.tiles*a.steps, hi = lo + a.tiles*a.steps;
    for (int i = 0; i < a.np && hi > 0; ++i) {
        const part &p = a.p[i];
        if (p.type == M5R_BF16 || p.type == IQ_F32) continue;
        const int n = p.rows/32;
        if (lo < n) {
            const int from = lo > 0 ? lo : 0, to = hi < n ? hi : n;
            bring(p.slot);
            switch (p.type) {
#ifndef IQ_ONLY
#define IQ_ONLY 0xFFFFFFFFu
#endif
#define IQ_CASE(t) case t: if constexpr ((IQ_ONLY >> t) & 1) dense_rows<t, NC>(a, p, from, to, col0, c, smem, f); break;
            IQ_CASE(M5R_Q3_K) IQ_CASE(M5R_IQ1_S) IQ_CASE(M5R_IQ1_M) IQ_CASE(M5R_IQ2_XXS) IQ_CASE(M5R_IQ2_XS) IQ_CASE(M5R_IQ2_S) IQ_CASE(M5R_IQ3_XXS) IQ_CASE(M5R_IQ3_S)
            IQ_CASE(M5R_IQ4_XS) IQ_CASE(M5R_Q4_K) IQ_CASE(M5R_Q5_K) IQ_CASE(M5R_Q6_K) IQ_CASE(M5R_Q8_0)
            }
            __syncthreads();
        }
        lo -= n; hi -= n;
    }
}
template <int NC>
static __global__ void __launch_bounds__(384, IQ_LB) dense(const dense_args a) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int col0 = blockIdx.y*NC;
    if ((int)blockIdx.x < a.f32) dense_f32<NC>(a, a.p[0], blockIdx.x*IQ_F32_ROWS, smem);
    else dense_block<NC>(a, col0, smem);
    if (a.count) {
        __syncthreads();
        if (threadIdx.x == 0) { __threadfence(); atomicAdd(a.count, 1); }
    }
}
// Few rows of many records, 8 bits: the 32 records of a tile are shared by 4 blocks of 8 warps.  Each adds its warps up in
// order; the last one to end adds the four sums, in order too.  sums: [tokens by NC][tile][quarter][NC][32], count: [tokens by NC][tile], left at 0.
#define IQ_WIDE_TILES 32
template <int NC>
static __global__ void __launch_bounds__(256, 2) dense_wide(const dense_args a, float *__restrict__ sums, int *__restrict__ count) {
    __shared__ float f[NC*256]; __shared__ int before;
    const int col0 = blockIdx.y*NC, tile = blockIdx.x >> 2, quarter = blockIdx.x & 3, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int RB = 32*m5r_bytes_dev(M5R_Q8_0);
    const part &p = a.p[0];
    const int r = quarter*8 + warp;
    const char *const w = p.w + (int64_t)(tile*32 + r)*RB;
    ahead<RB> h;
    ask<RB>(h, w, lane);
    cols_t c[NC]; float acc[NC];
#pragma unroll
    for (int k = 0; k < NC; ++k) { const int64_t t = min(col0 + k, a.T - 1); c[k] = {a.q + t*a.cols, a.s + t*(a.cols/32)}; acc[k] = 0.0f; }
    {
        rec_t<M5R_Q8_0> R;
        fetch<M5R_Q8_0>(R, w, lane);
        asked<RB>(h);
        mul<M5R_Q8_0, NC>(acc, R, c, r, (const uint8_t *)0);
    }
#pragma unroll
    for (int k = 0; k < NC; ++k) f[k*256 + threadIdx.x] = acc[k];
    __syncthreads();
    const int job = blockIdx.y*IQ_WIDE_TILES + tile;
    float *const mine = sums + (int64_t)job*4*NC*32;
    if (!warp)
#pragma unroll
        for (int k = 0; k < NC; ++k) {
#pragma unroll
            for (int i = 1; i < 8; ++i) acc[k] += f[k*256 + i*32 + lane];
            mine[(quarter*NC + k)*32 + lane] = acc[k];
        }
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) { before = atomicAdd(count + job, 1); __threadfence(); }
    __syncthreads();
    if (before != 3 || warp) return;
    if (!lane) count[job] = 0;
    __threadfence();
#pragma unroll
    for (int k = 0; k < NC; ++k) if (col0 + k < a.T) {
        const volatile float *const z = mine + k*32 + lane;
        p.out[(int64_t)(col0 + k)*p.rows + tile*32 + lane] = ((z[0] + z[NC*32]) + z[NC*64]) + z[NC*96];
    }
}
// 5 to 8 tokens at once: the weights are read once.  One tile of rows at a time, a.warps warps, the activations of the tokens woven.
template <int NC>
static __device__ __forceinline__ void many_tiles(const dense_args &a, uint8_t *smem) {
    const int col0 = blockIdx.y*NC;
    uint4 *const nq = (uint4 *)smem; float2 *const ns = (float2 *)(smem + NC*a.cols); float *const f = (float *)(smem + NC*(a.cols + a.cols/4));
#pragma unroll
    for (int k = 0; k < NC; ++k) {
        const int64_t t = min(col0 + k, a.T - 1);
        const uint4 *const q = (const uint4 *)(a.q + t*a.cols); const float2 *const s = a.s + t*(a.cols/32);
        for (int i = threadIdx.x; i < a.cols/16; i += blockDim.x) nq[i*NC + k] = q[i];
        if (threadIdx.x < a.cols/32) ns[threadIdx.x*NC + k] = s[threadIdx.x];
    }
    const woven<NC> c = {nq, ns};
    int lo = blockIdx.x*a.steps, hi = lo + a.steps;
    for (int i = 0; i < a.np && hi > 0; ++i) {
        const part &p = a.p[i];
        const int n = p.rows/32;
        if (lo < n) {
            const int from = lo > 0 ? lo : 0, to = hi < n ? hi : n;
            switch (p.type) {
#define X(t) case t: dense_rows<t, NC>(a, p, from, to, col0, c, smem, f); break;
            X(M5R_IQ4_XS) X(M5R_Q4_K) X(M5R_Q5_K) X(M5R_Q6_K) X(M5R_Q8_0)
#undef X
            }
            __syncthreads();
        }
        lo -= n; hi -= n;
    }
}
template <int NC> static __global__ void __launch_bounds__(256, 2) dense_many(const dense_args a) {          // 2048 or 4096 columns
    extern __shared__ __align__(16) uint8_t smem[];
    many_tiles<NC>(a, smem);
}
// 6144 columns: 12 warps, two records each, in the order `dense` adds them up.  The activations of 8 tokens fill most of a multiprocessor.
template <int NC> static __global__ void __launch_bounds__(384, 1) dense_tall(const dense_args a) {
    extern __shared__ __align__(16) uint8_t smem[];
    many_tiles<NC>(a, smem);
}
static inline bool many_takes(int type) { return type == M5R_IQ4_XS || type == M5R_Q4_K || type == M5R_Q5_K || type == M5R_Q6_K || type == M5R_Q8_0; }
// Multiprocessors of the card: a product is cut in about two blocks for each.
static inline int processors(void) {
    static const int n = [] { int dev = 0, v = 0; return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && v > 0 ? v : 82; }();
    return n;
}
#ifndef IQ_BLOCKS
#define IQ_BLOCKS (2*processors())
#endif
#ifndef IQ_SPREAD
#define IQ_SPREAD processors()
#endif
struct dense_plan { int blocks, threads, smem; };
static inline dense_plan plan_dense(dense_args &a, int NC) {
    a.nrec = a.cols/256;
    a.warps = a.nrec <= 12 ? a.nrec : a.nrec % 12 == 0 ? 12 : 8;       // a block of `dense` has 384 threads at most
    const auto lut_of = [](int t) { switch (t) {
#define X(t) case t: return (int)tr<t>::LUT;
        X(M5R_Q3_K) X(M5R_IQ1_S) X(M5R_IQ1_M) X(M5R_IQ2_XXS) X(M5R_IQ2_XS) X(M5R_IQ2_S) X(M5R_IQ3_XXS) X(M5R_IQ3_S)
#undef X
        } return 0; };
    int tiles = 0; a.f32 = a.bf = a.lut = 0; a.near = a.nrec <= (NC > 4 ? 8 : 16);
    for (int i = 0; i < a.np; ++i) {
        if (a.p[i].type == IQ_F32) { a.f32 = (a.p[i].rows + IQ_F32_ROWS - 1)/IQ_F32_ROWS; continue; }
        if (a.p[i].type == M5R_BF16) { a.bf += (a.p[i].rows + IQ_BF16_ROWS - 1)/IQ_BF16_ROWS; continue; }
        tiles += a.p[i].rows/32;
        const int l = lut_of(a.p[i].type); if (l > a.lut) a.lut = l;
    }
    a.tiles = a.warps <= 6 ? 12/a.warps : 1;
    while (a.tiles > 1 && tiles/a.tiles < IQ_SPREAD) a.tiles /= 2;        // few tiles: more blocks, every multiprocessor works
    const int wide = (tiles + a.tiles - 1)/a.tiles, first = a.f32 + a.bf, room = first < IQ_BLOCKS/2 ? IQ_BLOCKS - first : IQ_BLOCKS/2;
    a.steps = (wide + room - 1)/room; if (a.steps < 1) a.steps = 1;
    const int b = first + (wide + a.steps - 1)/a.steps; const bool q = tiles > 0;
    const int threads = 32*a.warps*a.tiles, use = a.lut + (a.near ? NC*(a.cols + a.cols/4) : 0) + threads*NC*4, bf = IQ_BF16_ROWS*NC*(threads/32)*4;
    dense_plan r = {b, threads, q ? use : 16};
    if (bf > r.smem) r.smem = bf;
    if (a.f32) { const int f = IQ_F32_ROWS*NC*(threads/32)*4; if (f > r.smem) r.smem = f; if (r.smem < 256) r.smem = 256; }
    return r;
}

// ---- Routed experts ---------------------------------------------------------------------------------------------------
// Slots of all the layers share two pools; an expert starts at a multiple of 24576 bytes, which divides every size.
#define M5R_UNIT 24576
// n experts to compute; expert j serves the pairs col[first .. first + cnt), a pair = token*K + rank.
// cnt + JOB_LATE: its weights are still on their way.  They are there when `ready` reaches late[0] (up) and late[1] (down).
struct job { int up, dn, cnt, first; };
struct jobs { int n, late[2], hold; job j[1]; };       // the pairs follow the experts.  hold: `order` waits for late[1] itself, no job is late
#define JOB_LATE 65536
#ifdef __HIP_PLATFORM_AMD__
// A copy made beside a running kernel may stay unseen until that kernel ends: no block waits for a mark.  The late experts have launches
// of their own, after the event of their copies (m5iq_experts_late), and `ready` tells which experts a launch takes: 0 all, 1 those already there, 2 the late ones.
static __device__ __forceinline__ bool other_turn(const jobs *__restrict__ J, int i, const volatile int *ready) {
    const uintptr_t turn = (uintptr_t)ready;
    return turn && (turn == 2) != (J->j[i].cnt >= JOB_LATE);
}
static __device__ __forceinline__ job take(const jobs *__restrict__ J, int i, int, const volatile int *) {
    job j = J->j[i];
    j.cnt &= JOB_LATE - 1;
    return j;
}
#else
static __device__ __forceinline__ bool other_turn(const jobs *__restrict__, int, const volatile int *) { return false; }
static __device__ __forceinline__ job take(const jobs *__restrict__ J, int i, int part, const volatile int *ready) {
    job j = J->j[i];
    if (j.cnt >= JOB_LATE) {
        j.cnt -= JOB_LATE;
        if (threadIdx.x == 0) { const uint32_t want = (uint32_t)J->late[part]; while ((int)((uint32_t)*ready - want) < 0) {} __threadfence(); }   /* the marks may wrap; no line of the slot may stay in L1 */
        __syncthreads();
    }
    return j;
}
#endif
#define IQ_FE 4096
#define IQ_LD 768

template <int NC> static __device__ __forceinline__ void pairs(const int *col, int cnt, int at, int (&p)[NC]) {
#pragma unroll
    for (int k = 0; k < NC; ++k) p[k] = col[min(at + k, cnt - 1)];
}

// Up: 4096 rows of 768, three records for the 32 rows of a warp; the squared ReLU of the result is quantized at once for the
// down product: h[pair][4096], hs[pair][128].  The work does not depend on the number of pairs served together.
template <int TY, int NC>
static __device__ __forceinline__ void up_rows(const char *w, const int *col, int cnt, int at, int tile, int lane, const int8_t *q, const float2 *s, const uint8_t *lut,
                                               int8_t *__restrict__ h, float2 *__restrict__ hs, int K, float clamp) {
    constexpr int RB = 32*m5r_bytes_dev(TY);
    int p[NC]; cols_t c[NC]; float acc[NC];
    pairs<NC>(col, cnt, at, p);
#pragma unroll
    for (int k = 0; k < NC; ++k) { const int t = p[k]/K; c[k] = {q + t*IQ_LD, s + t*(IQ_LD/32)}; acc[k] = 0.0f; }
#pragma unroll 1
    for (int r = 0; r < 3; ++r) {
        rec_t<TY> R; ahead<RB> x;
        fetch<TY>(R, w + r*RB, lane);
        mul<TY, NC>(acc, R, c, r, lut, [&]() { ask<RB>(x, w + min(r + 1, 2)*RB, lane); });
        asked<RB>(x);
    }
#pragma unroll
    for (int k = 0; k < NC; ++k) if (at + k < cnt) {
        const float v = clamp < 0.0f ? m5a_sqrelu(acc[k], -clamp, __fdiv_rn(-1.0f, clamp)) : act(acc[k], clamp);   // < 0: the bits of cpu.cpp
        float m = v;
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
        const float r = m > 0.0f ? 127.0f/m : 0.0f, d = m*(1.0f/127.0f);
        h[(int64_t)p[k]*IQ_FE + tile*32 + lane] = (int8_t)__float2int_rn(v*r);
        if (lane == 0) hs[(int64_t)p[k]*(IQ_FE/32) + tile] = make_float2(d, 0.0f);
    }
}
#ifndef IQ_EB
#define IQ_EB 2
#endif
template <int TY, int NC>
static __global__ void __launch_bounds__(256, IQ_EB) expert_up(const jobs *__restrict__ J, int max_jobs, const char *__restrict__ pool, const int8_t *__restrict__ q, const float2 *__restrict__ s,
                                                               int8_t *__restrict__ h, float2 *__restrict__ hs, int K, float clamp, const volatile int *ready) {
    if ((int)blockIdx.y >= J->n || other_turn(J, blockIdx.y, ready)) return;
    constexpr int L = tr<TY>::LUT;
    __shared__ __align__(16) uint8_t smem[L + NC*(IQ_LD + IQ_LD/4)];
    const job j = take(J, blockIdx.y, 0, ready);
    const int *const col = (const int *)&J->j[max_jobs] + j.first;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tile = blockIdx.x*8 + warp;
    constexpr int RB = 32*m5r_bytes_dev(TY);
    const char *const w = pool + (int64_t)j.up*M5R_UNIT + (int64_t)tile*3*RB;
    ahead<RB> x;
    ask<RB>(x, w, lane);
    fill<TY>(smem, threadIdx.x, 256);
    int8_t *const nq = (int8_t *)(smem + L); float2 *const ns = (float2 *)(nq + NC*IQ_LD);
    for (int i = threadIdx.x; i < NC*IQ_LD/16; i += 256) ((uint4 *)nq)[i] = ((const uint4 *)q)[i];   // a token for each column: there are never more
    for (int i = threadIdx.x; i < NC*IQ_LD/64; i += 256) ((uint4 *)ns)[i] = ((const uint4 *)s)[i];
    __syncthreads();
    asked<RB>(x);
    for (int at = 0; at < j.cnt;) {
        const int left = j.cnt - at;
        if (left == 1 || NC == 1) { up_rows<TY, 1>(w, col, j.cnt, at, tile, lane, nq, ns, smem, h, hs, K, clamp); at += 1; }
        else if (left == 2 || NC == 2) { if constexpr (NC >= 2) up_rows<TY, 2>(w, col, j.cnt, at, tile, lane, nq, ns, smem, h, hs, K, clamp); at += 2; }
        else { if constexpr (NC == 4) up_rows<TY, 4>(w, col, j.cnt, at, tile, lane, nq, ns, smem, h, hs, K, clamp); at += 4; }
    }
}

// Down: 768 rows of 4096, 8 warps share the 16 records of 32 rows: out[pair][768], summed over the experts afterwards.
template <int TY, int NC>
static __device__ __forceinline__ void down_rows(const char *w, const int *col, int cnt, int at, int tile, int warp, int lane, const int8_t *__restrict__ h, const float2 *__restrict__ hs,
                                                 uint8_t *smem, float *f, float *__restrict__ out) {
    constexpr int RB = 32*m5r_bytes_dev(TY);
    int p[NC]; cols_t c[NC]; float acc[NC];
    pairs<NC>(col, cnt, at, p);
#pragma unroll
    for (int k = 0; k < NC; ++k) { c[k] = {h + (int64_t)p[k]*IQ_FE, hs + (int64_t)p[k]*(IQ_FE/32)}; acc[k] = 0.0f; }
#pragma unroll 1
    for (int r = warp; r < 16; r += 8) {
        rec_t<TY> R; ahead<RB> x;
        fetch<TY>(R, w + r*RB, lane);
        mul<TY, NC>(acc, R, c, r, smem, [&]() { ask<RB>(x, w + (warp + 8)*RB, lane); });
        asked<RB>(x);
    }
#pragma unroll
    for (int k = 0; k < NC; ++k) f[(k*8 + warp)*32 + lane] = acc[k];
    __syncthreads();
    if (warp < NC && at + warp < cnt) {
        float v = f[(warp*8)*32 + lane];
#pragma unroll
        for (int i = 1; i < 8; ++i) v += f[(warp*8 + i)*32 + lane];
        out[(int64_t)col[at + warp]*IQ_LD + tile*32 + lane] = v;
    }
}
template <int TY, int NC>
static __global__ void __launch_bounds__(256, IQ_EB) expert_down(const jobs *__restrict__ J, int max_jobs, const char *__restrict__ pool, const int8_t *__restrict__ h, const float2 *__restrict__ hs,
                                                                 float *__restrict__ out, const volatile int *ready) {
    if ((int)blockIdx.y >= J->n || other_turn(J, blockIdx.y, ready)) return;
    __shared__ __align__(16) uint8_t lut[tr<TY>::LUT + 16];
    __shared__ float f[NC*8*32];
    const job j = take(J, blockIdx.y, 1, ready);
    const int *const col = (const int *)&J->j[max_jobs] + j.first;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tile = blockIdx.x;
    constexpr int RB = 32*m5r_bytes_dev(TY);
    const char *const w = pool + (int64_t)j.dn*M5R_UNIT + (int64_t)tile*16*RB;
    ahead<RB> x;
    ask<RB>(x, w + warp*RB, lane);
    fill<TY>(lut, threadIdx.x, 256);
    __syncthreads();
    asked<RB>(x);
    for (int at = 0; at < j.cnt;) {
        const int left = j.cnt - at;
        if (left == 1 || NC == 1) { down_rows<TY, 1>(w, col, j.cnt, at, tile, warp, lane, h, hs, lut, f, out); at += 1; }
        else if (left == 2 || NC == 2) { if constexpr (NC >= 2) down_rows<TY, 2>(w, col, j.cnt, at, tile, warp, lane, h, hs, lut, f, out); at += 2; }
        else { if constexpr (NC == 4) down_rows<TY, 4>(w, col, j.cnt, at, tile, warp, lane, h, hs, lut, f, out); at += 4; }
        if (at < j.cnt) __syncthreads();
    }
}

}  // namespace m5iq
