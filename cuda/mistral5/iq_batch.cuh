// The packed low-bit weights of pack.h times many activation columns, on the tensor cores: reading a prompt.
//
// A block takes 32 rows and up to 64 columns, or 128 (m5iq_wide).  For each record, its 8 warps decode the 256 weights of the
// rows once, to exact int8 in shared memory with one scale for 16 weights, then multiply them by the int8 activations (one scale
// for 32 values).  A result does not depend on the other columns, nor on the width of the block.  Credits: see iq.cuh.
#pragma once
#include "iq.cuh"
#include "iq.h"
#ifdef __HIP_PLATFORM_AMD__
#include "../../rocm/ds4_amd_tiles.cuh"
#endif

namespace m5iq {

#ifndef __HIP_PLATFORM_AMD__
static __device__ __forceinline__ void mma16(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}
static __device__ __forceinline__ void mma32(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif
static __device__ __forceinline__ uint32_t addb(uint32_t a, uint32_t b) { return __vadd4(a, b); }

// Weights 32*B .. 32*B + 31 of a row as int8, the scales of its two halves, and the offset of Q4_K.
template <int TY, int B>
static __device__ __forceinline__ void dec(const char *rec, int lane, const uint8_t *lut, uint4 (&v)[2], float &f0, float &f1, float &mn) {
    using t = tr<TY>;
    constexpr int N = t::N;
    const char *const tail = rec + N*128;
    lut = table<TY>(lut);
    mn = 0.0f;
    if constexpr (N == 64) {
        v[0] = ((const uint4 *)(rec + 2*B*512))[lane]; v[1] = ((const uint4 *)(rec + (2*B + 1)*512))[lane];
        f0 = f1 = __half2float(((const half *)tail)[lane*8 + B]);
    } else if constexpr (TY == M5R_Q5_K || TY == M5R_Q6_K) {
        constexpr int H = TY == M5R_Q6_K ? (B >> 2)*6 : 0, L = TY == M5R_Q6_K ? H + (B & 3) : B;       // group of 4 words
        const uint4 z = ((const uint4 *)(rec + L*512))[lane];
        if constexpr (TY == M5R_Q5_K) {
            const uint32_t y = ((const uint32_t *)(rec + (8 + (B >> 2))*512))[4*lane + (B & 3)];
            v[0] = make_uint4(q5(z.x, y, 0), q5(z.x, y, 1), q5(z.y, y, 2), q5(z.y, y, 3)); v[1] = make_uint4(q5(z.z, y, 4), q5(z.z, y, 5), q5(z.w, y, 6), q5(z.w, y, 7));
            const uint4 st = ((const uint4 *)tail)[lane]; const half2 h = *(const half2 *)&st.x;
            const uint64_t s = (uint64_t)(st.w & 0xFFFFu) << 32 | st.y, m = (uint64_t)(st.w >> 16) << 32 | st.z;
            f0 = f1 = __low2float(h)*(float)((uint32_t)(s >> 6*B) & 63); mn = -__high2float(h)*(float)((uint32_t)(m >> 6*B) & 63);
        } else {
            const uint2 y = ((const uint2 *)(rec + (H + 4 + ((B & 3) >> 1))*512))[2*lane + (B & 1)];
            v[0] = make_uint4(q6(z.x, y.x, 0), q6(z.x, y.x, 1), q6(z.y, y.x, 2), q6(z.y, y.x, 3)); v[1] = make_uint4(q6(z.z, y.y, 0), q6(z.z, y.y, 1), q6(z.w, y.y, 2), q6(z.w, y.y, 3));
            const float d = __half2float(((const half *)(tail + 512))[lane]); const int8_t *const sc = (const int8_t *)tail + 16*lane + 2*B;
            f0 = d*(float)sc[0]; f1 = d*(float)sc[1];
        }
    } else if constexpr (N == 32) {
        const uint4 z = ((const uint4 *)(rec + B*512))[lane];
        for (int h = 0; h < 2; ++h) {
            const uint32_t x = h ? z.z : z.x, y = h ? z.w : z.y;
            if constexpr (TY == M5R_Q4_K) v[h] = make_uint4(x & 0x0F0F0F0Fu, (x >> 4) & 0x0F0F0F0Fu, y & 0x0F0F0F0Fu, (y >> 4) & 0x0F0F0F0Fu);
            else {
                const auto nl = [](uint32_t n) {
                    const uint32_t i = n & 0x7777u, hi = prmt(0x0000FF00u, 0u, (n >> 3) & 0x1111u);
                    return (prmt(0xBFAD9881u, 0xF6EADDCFu, i) & ~hi) | (prmt(0x26190D01u, 0x71594535u, i) & hi);
                };
                v[h] = make_uint4(nl(x), nl(x >> 16), nl(y), nl(y >> 16));
            }
        }
        if constexpr (TY == M5R_Q4_K) {
            const uint4 st = ((const uint4 *)tail)[lane]; const half2 h = *(const half2 *)&st.x;
            const uint64_t s = (uint64_t)(st.w & 0xFFFFu) << 32 | st.y, m = (uint64_t)(st.w >> 16) << 32 | st.z;
            f0 = f1 = __low2float(h)*(float)((uint32_t)(s >> 6*B) & 63); mn = -__high2float(h)*(float)((uint32_t)(m >> 6*B) & 63);
        } else {
            const uint64_t s = (uint64_t)((const uint16_t *)(tail + 128))[lane] << 32 | ((const uint32_t *)tail)[lane];
            f0 = f1 = __half2float(((const half *)(tail + 192))[lane])*((float)((uint32_t)(s >> 6*B) & 63) - 32.0f);
        }
    } else if constexpr (TY == M5R_Q3_K) {
        const uint3 z = make_uint3(((const uint32_t *)(rec + (3*B & ~3)*128))[4*lane + (3*B & 3)], ((const uint32_t *)(rec + ((3*B + 1) & ~3)*128))[4*lane + ((3*B + 1) & 3)],
                                   ((const uint32_t *)(rec + ((3*B + 2) & ~3)*128))[4*lane + ((3*B + 2) & 3)]);
        for (int h = 0; h < 2; ++h) {
            const uint32_t x = h ? z.y : z.x, y = z.z >> 4*h;
            const auto q3 = [&](int j) { return ((x >> 2*j) & 0x03030303u) | ((y >> j) & 0x01010101u)*0xFCu; };
            v[h] = make_uint4(q3(0), q3(1), q3(2), q3(3));
        }
        const uint2 s = ((const uint2 *)tail)[lane]; const uint32_t s2 = ((const uint32_t *)(tail + 256))[lane];
        const uint32_t w = B < 2 ? s.x >> 12*B : B == 2 ? __funnelshift_rc(s.x, s.y, 24) : B < 5 ? s.y >> ((12*B - 32) & 31) : B == 5 ? __funnelshift_rc(s.y, s2, 28) : s2 >> ((12*B - 64) & 31);
        const float d = __half2float(((const half *)(tail + 384))[lane]);
        f0 = d*((float)(w & 63) - 32.0f); f1 = d*((float)((w >> 6) & 63) - 32.0f);
    } else {
        constexpr int lo = B ? (N*4*B - 3)/32 : 0, hi = (N*(4*B + 4) - 1)/32, F = N & ~3;
        words<N> x;
#pragma unroll
        for (int j = 0; j <= N; ++j) x.w[j] = 0;
#pragma unroll
        for (int j = 0; j < F; j += 4) if (j + 3 >= lo && j <= hi) { const uint4 z = ((const uint4 *)(rec + j*128))[lane]; x.w[j] = z.x; x.w[j + 1] = z.y; x.w[j + 2] = z.z; x.w[j + 3] = z.w; }
        if ((N & 2) && hi >= F) { const uint2 z = ((const uint2 *)(rec + F*128))[lane]; x.w[F] = z.x; x.w[F + 1] = z.y; }
        if ((N & 1) && hi >= N - 1) x.w[N - 1] = ((const uint32_t *)(rec + (N & ~1)*128))[lane];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int at = N*(4*B + e);
            uint2 g;
            if constexpr (TY == M5R_IQ1_M) {
                const uint32_t k = code<N>(x, at, 2), u = *(const uint32_t *)(lut + (k & 0x1FFCu)), f = (k & 0x2000u) ? 0xF7F7F7F7u : 0xF9F9F9F9u;
                g = make_uint2(addb((u & 0x0F0F0F0Fu) << 3, f), addb((u >> 1) & 0x78787878u, f));
            } else if constexpr (TY == M5R_IQ1_S) {
                const uint32_t u = *(const uint32_t *)(lut + (code<N>(x, at, 2) & 0x1FFCu)), f = ((const uint32_t *)tail)[lane] >> (24 + B) & 1 ? 0xF7F7F7F7u : 0xF9F9F9F9u;
                g = make_uint2(addb((u & 0x0F0F0F0Fu) << 3, f), addb((u >> 1) & 0x78787878u, f));
            } else {
                uint2 f;
                if constexpr (N < 20) {
                    const uint32_t k = code<N>(x, at, 3);
                    g = *(const uint2 *)(lut + (k & (((1u << t::IDX) - 1) << 3)));
                    f = signs<TY>(k >> (t::IDX + 3));
                } else {
                    const uint32_t k = code<N>(x, at, 2);
                    g = make_uint2(*(const uint32_t *)(lut + (k & (((1u << t::IDX) - 1) << 2))), *(const uint32_t *)(lut + ((k >> t::IDX) & (((1u << t::IDX) - 1) << 2))));
                    f = signs<TY>(k >> (2*t::IDX + 2));
                }
                g.x ^= f.x; g.y ^= f.y;
                if constexpr (TY != M5R_IQ3_S) { g.x += f.x & 0x01010101u; g.y += f.y & 0x01010101u; }
            }
            uint4 &o = v[e >> 1];
            if (e & 1) { o.z = g.x; o.w = g.y; } else { o.x = g.x; o.y = g.y; }
        }
        if constexpr (TY == M5R_IQ2_XS || TY == M5R_IQ2_S) {
            const uint32_t w = (((const uint2 *)tail)[lane].x*(B < 4) + ((const uint2 *)tail)[lane].y*(B >= 4)) >> 8*(B & 3);
            const float d = __half2float(((const half *)(tail + 256))[lane])*0.125f;
            f0 = d*(float)(2*(w & 15) + 1); f1 = d*(float)(2*((w >> 4) & 15) + 1);
        } else if constexpr (TY == M5R_IQ1_M) {
            const uint64_t s = (uint64_t)((const uint16_t *)(tail + 128))[lane] << 32 | ((const uint32_t *)tail)[lane];
            const float d = __half2float(((const half *)(tail + 192))[lane])*0.125f; const uint32_t w = (uint32_t)(s >> 6*B);
            f0 = d*(float)(2*(w & 7) + 1); f1 = d*(float)(2*((w >> 3) & 7) + 1);
        } else if constexpr (TY == M5R_IQ1_S) {
            f0 = f1 = __half2float(((const half *)(tail + 128))[lane])*0.125f*(float)(2*((((const uint32_t *)tail)[lane] >> 3*B) & 7) + 1);
        } else {
            const uint32_t w = ((const uint32_t *)tail)[lane] >> 4*B;
            f0 = f1 = __half2float(((const half *)(tail + 128))[lane])*(TY == M5R_IQ3_S ? 1.0f : TY == M5R_IQ2_XXS ? 0.125f : 0.25f)*(float)(2*(w & 15) + 1);
        }
    }
}

// The activations of a prompt lie in the order the tensor cores take them: 8 columns together, 64 values of each, a lane its
// four words in a row.  Read as rows, one load of a warp touched 8 cache lines, and that, not the decoding, set the pace.
static __device__ __forceinline__ int64_t tiled_word(int64_t c, int w, int cols) { return (c >> 3)*2*cols + (w >> 4)*128 + ((c & 7)*4 + (w & 3))*4 + ((w >> 2) & 3); }
static __device__ __forceinline__ int64_t tiled_scale(int64_t c, int b, int cols) { return (c >> 3)*(cols/4) + b*8 + (c & 7); }

// As `quantize`, a column a grid.y.
static __global__ void quantize_tiled(const float *__restrict__ x, int8_t *__restrict__ q, float2 *__restrict__ s, int cols) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x, c = blockIdx.y;
    if (i >= cols/4) return;
    const float4 v = ((const float4 *)(x + (int64_t)c*cols))[i];
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int o = 4; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    const float d = m*(1.0f/127.0f), r = m > 0.0f ? 127.0f/m : 0.0f;
    const int a = __float2int_rn(v.x*r), b = __float2int_rn(v.y*r), e = __float2int_rn(v.z*r), f = __float2int_rn(v.w*r);
    ((uint32_t *)q)[tiled_word(c, i, cols)] = (a & 255) | (b & 255) << 8 | (e & 255) << 16 | (uint32_t)f << 24;
    int t = a + b + e + f;
    for (int o = 4; o; o >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, o);
    if ((i & 7) == 0) s[tiled_scale(c, i >> 3, cols)] = make_float2(d, d*(float)t);
}
// The rows src[c] of quantized activations, a column a grid.y.
static __global__ void gather_tiled(const int8_t *__restrict__ q, const float2 *__restrict__ s, const int *__restrict__ src, int8_t *__restrict__ qo, float2 *__restrict__ so, int cols) {
    const int i = threadIdx.x, c = blockIdx.y; const int64_t r = src[c];
    for (int w = i; w < cols/4; w += blockDim.x) ((uint32_t *)qo)[tiled_word(c, w, cols)] = ((const uint32_t *)(q + r*cols))[w];
    for (int b = i; b < cols/32; b += blockDim.x) so[tiled_scale(c, b, cols)] = s[r*(cols/32) + b];
}

#define IQ_ROW 272                                         // bytes of a row of decoded weights: 16 more than 256 keep the banks apart
static __device__ __forceinline__ float silu(float x) { return x/(1.0f + expf(-x)); }
struct batch_args {
    const char *w; uint64_t stride;                        // matrices of `stride` bytes
    const int *xmap, *bounds, *dst;                        // matrix of slot e; its columns; their output row (NULL: same)
    const int8_t *q; const float2 *s; int cols, rows, n;   // tiled activations; n: columns in all
    float *out; int8_t *out8; float2 *outs; float clamp;
    const char *const *addr; uint64_t off, glu;             // addr: where expert xmap[e] is, the matrix `off` bytes further.  glu: from the gates to the up matrix
    int across;                                            // the columns are grid.x and the rows grid.z
    int pitch;                                             // not 0: matrix e has the columns e*cols .. of one of `pitch`, and so its activations; its results after those of the others
    long long *sum; const float *weight, *gate;            // UP = -1: dst is token*9 + rank, the result times weight[token*8 + rank], or the sigmoid of gate[token] for rank 8
};

#ifdef __HIP_PLATFORM_AMD__
#include "../../rocm/iq_batch_amd.cuh"
#else
// One matrix a grid.y, 32 rows a grid.x, NT*32 columns a grid.z, from the multiple of 8 before its first one.  `across`
// swaps x and z: the blocks that read the same weights then run together and find them in the L2 cache, instead of reading
// the whole matrix from memory again for every group of columns.  UP: squared ReLU then int8, as expert_up, tiled; UP = 2: SwiGLU, the gates first.  UP = -1: added to `sum`, a row a token, in units of
// 2^-32: integers, so that the sum does not depend on the order the experts come in.
template <int TY, int NT, int UP>
static __global__ void __launch_bounds__(256) batch(const batch_args a) {
    using t = tr<TY>;
    constexpr int NC = NT*32, RB = 32*m5r_bytes_dev(TY);
    const int e = blockIdx.y, tile = a.across ? blockIdx.z : blockIdx.x, b0 = a.bounds ? a.bounds[e] : 0, b1 = a.bounds ? a.bounds[e + 1] : a.n;
    const int at = (b0 & ~7) + (a.across ? blockIdx.x : blockIdx.z)*NC;      // its columns: b0 .. b1 - 1 of `at`, at + 1 ..
    if (at >= b1 || b0 >= b1) return;
    __shared__ __align__(16) uint8_t lut[t::LUT + 16];
    __shared__ __align__(16) uint8_t W[32*IQ_ROW > NC*32*4*(UP > 0) ? 32*IQ_ROW : NC*32*4*(UP > 0)];
    __shared__ float S[17][32];                            // scales [half][row]; for Q4_K and Q5_K the offsets are in [8 + block]
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int id = a.xmap ? a.xmap[e] : e;
    const int64_t pitch = UP == 0 && a.pitch ? a.pitch : a.cols, part = UP == 0 && a.pitch ? e : 0;
    const char *w = (a.addr ? a.addr[id] + a.off : a.w + (uint64_t)id*a.stride) + (uint64_t)tile*(pitch/256)*RB;
    fill<TY>(lut, threadIdx.x, 256);
    __syncthreads();
    const int mt = warp & 1, nt = warp >> 1, r0 = lane >> 2, k4 = lane & 3;       // 2 x 4 warps: 16 rows x 8*NT columns each
    const int8_t *q[NT]; const float2 *s[NT];              // B holds column lane/4, C holds columns 2*(lane%4) and the next
#pragma unroll
    for (int i = 0; i < NT; ++i) { const int64_t g = min(at/8 + nt + 4*i, (a.n - 1)/8)*8; q[i] = a.q + g*pitch + part*(a.cols/64)*512 + lane*16; s[i] = a.s + g*(pitch/32) + part*(a.cols/32)*8 + 2*k4; }
    const bool none = at + nt*8 >= b1;                     // no column for this warp
    float acc[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    float gate[UP == 2 ? NT : 1][4];
    for (int pass = 0; pass < (UP == 2 ? 2 : 1); ++pass) {
    if (UP == 2 && pass) {
        w += a.glu - (uint64_t)(a.cols/256)*RB;
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) { gate[UP == 2 ? i : 0][j] = acc[i][j]; acc[i][j] = 0.0f; }
    }
    for (int r = 0; r < a.cols/256; ++r, w += RB) {
        {
            uint4 v[2]; float f0, f1, mn;
            const char *const rec = w;
            switch (warp) {
#define IQ_B(b) case b: dec<TY, b>(rec, lane, lut, v, f0, f1, mn); break;
            IQ_B(0) IQ_B(1) IQ_B(2) IQ_B(3) IQ_B(4) IQ_B(5) IQ_B(6) default: dec<TY, 7>(w, lane, lut, v, f0, f1, mn);
            }
            ((uint4 *)(W + lane*IQ_ROW))[2*warp] = v[0]; ((uint4 *)(W + lane*IQ_ROW))[2*warp + 1] = v[1];
            if constexpr (t::HALF) { S[2*warp][lane] = f0; S[2*warp + 1][lane] = f1; }
            else { S[warp][lane] = f0; if (with_min(TY)) S[8 + warp][lane] = mn; }
        }
        __syncthreads();
        const uint8_t *const W0 = W + (mt*16 + r0)*IQ_ROW + 4*k4;
        uint4 z[NT];
        if (!none)
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (!(b & 1))
#pragma unroll
                for (int i = 0; i < NT; ++i) z[i] = *(const uint4 *)(q[i] + (r*4 + b/2)*512);
            int c[NT][4];
#pragma unroll
            for (int i = 0; i < NT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0;
            float2 y[NT*2];
#pragma unroll
            for (int i = 0; i < NT; ++i) { const float4 v = *(const float4 *)(s[i] + (r*8 + b)*8); y[2*i] = make_float2(v.x, v.y); y[2*i + 1] = make_float2(v.z, v.w); }
            const auto flush = [&](int k) {
                const float s0 = S[k][mt*16 + r0], s1 = S[k][mt*16 + r0 + 8];
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    acc[i][0] = fmaf((float)c[i][0]*s0, y[2*i].x, acc[i][0]); acc[i][1] = fmaf((float)c[i][1]*s0, y[2*i + 1].x, acc[i][1]);
                    acc[i][2] = fmaf((float)c[i][2]*s1, y[2*i].x, acc[i][2]); acc[i][3] = fmaf((float)c[i][3]*s1, y[2*i + 1].x, acc[i][3]);
                    c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0;
                }
            };
            const uint32_t *const w0 = (const uint32_t *)(W0 + 32*b), *const w8 = (const uint32_t *)(W0 + 8*IQ_ROW + 32*b);
            if constexpr (t::HALF) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t a0 = w0[4*h], a1 = w8[4*h];
#pragma unroll
                    for (int i = 0; i < NT; ++i) mma16(c[i], a0, a1, (b & 1 ? h ? z[i].w : z[i].z : h ? z[i].y : z[i].x));
                    flush(2*b + h);
                }
            } else {                                       // one scale for the 32 weights: one product
                const uint32_t a0 = w0[0], a1 = w8[0], a2 = w0[4], a3 = w8[4];
#pragma unroll
                for (int i = 0; i < NT; ++i) mma32(c[i], a0, a1, a2, a3, b & 1 ? z[i].z : z[i].x, b & 1 ? z[i].w : z[i].y);
                flush(b);
            }
            if constexpr (with_min(TY)) {
                const float m0 = S[8 + b][mt*16 + r0], m1 = S[8 + b][mt*16 + r0 + 8];
#pragma unroll
                for (int i = 0; i < NT; ++i) { acc[i][0] = fmaf(m0, y[2*i].y, acc[i][0]); acc[i][1] = fmaf(m0, y[2*i + 1].y, acc[i][1]); acc[i][2] = fmaf(m1, y[2*i].y, acc[i][2]); acc[i][3] = fmaf(m1, y[2*i + 1].y, acc[i][3]); }
            }
        }
        __syncthreads();
    }
    }
    const auto outrow = [&](int p) { return (int64_t)(a.dst ? a.dst[p] : p); };
    if constexpr (UP == -1) {
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = at + (nt + 4*i)*8 + 2*k4 + j;
                if (c < b0 || c >= b1) continue;
                const int d = a.dst[c], tok = d/9, rank = d - tok*9;
                const float f = (rank < 8 ? a.weight[(int64_t)tok*8 + rank] : 1.0f/(1.0f + expf(-a.gate[tok])))*4294967296.0f;
                unsigned long long *const o = (unsigned long long *)a.sum + (int64_t)tok*a.rows + tile*32 + mt*16 + r0;
                atomicAdd(o, (unsigned long long)__float2ll_rn(acc[i][j]*f)); atomicAdd(o + 8, (unsigned long long)__float2ll_rn(acc[i][2 + j]*f));
            }
    } else if constexpr (UP == 0) {
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = at + (nt + 4*i)*8 + 2*k4 + j;
                if (c >= b0 && c < b1) { float *o = a.out + (outrow(c) + part*a.n)*a.rows + tile*32 + mt*16 + r0; o[0] = acc[i][j]; o[8] = acc[i][2 + j]; }
            }
    } else {
        float *const F = (float *)W;                       // [column][row]
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float *o = F + ((nt + 4*i)*8 + 2*k4 + j)*32 + mt*16 + r0;
                if constexpr (UP == 2) { o[0] = silu(gate[i][j])*acc[i][j]; o[8] = silu(gate[i][2 + j])*acc[i][2 + j]; }
                else { o[0] = act(acc[i][j], a.clamp); o[8] = act(acc[i][2 + j], a.clamp); }
            }
        __syncthreads();
        for (int c = warp; c < NC && at + c < b1; c += 8) {
            if (at + c < b0) continue;
            const float v = F[c*32 + lane];
            float m = UP == 2 ? fabsf(v) : v;
#pragma unroll
            for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
            const float r = m > 0.0f ? 127.0f/m : 0.0f, d = m*(1.0f/127.0f);
            const int k = tile*32 + lane;
            a.out8[tiled_word(at + c, k >> 2, a.rows)*4 + (k & 3)] = (int8_t)__float2int_rn(v*r);
            if (lane == 0) a.outs[tiled_scale(at + c, tile, a.rows)] = make_float2(d, 0.0f);
        }
    }
}

#endif

// n matrices; cols: the most columns of one, with those before its first up to the multiple of 8.
template <int TY, int NT, int UP> static void batch_go(const batch_args &a, int n, int cols, cudaStream_t st) {
    const int tiles = a.rows/32, groups = (cols + NT*32 - 1)/(NT*32);
    batch<TY, NT, UP><<<a.across ? dim3(groups, n, tiles) : dim3(tiles, n, groups), 256, 0, st>>>(a);
}

#ifndef __HIP_PLATFORM_AMD__
// The products of `batch`, to the bit, in fewer steps.  A block has 64 rows, or 32 rows of the gates and the same 32 of the up matrix, so
// that the activations, most of what `batch` reads, are read half as often.  The integer sums start at 2^23 + 2^22 seen as a float: their
// bits are then a float too, with no conversion, and one fused step takes that start away and applies the scale (start times scale has at
// most 20 bits: exact).  The scales of a step lie together, one load for the four of them.
#define IQ_START 12582912.0f                               // 0x4B400000; the sums of 32 products stay below 2^20
static __device__ __forceinline__ void mma16_from(uint32_t (&c)[4], uint32_t a0, uint32_t a1, uint32_t b, uint32_t z) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a0), "r"(a1), "r"(b), "r"(z));
}
static __device__ __forceinline__ void mma32_from(uint32_t (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t z) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
}
template <int TY, int NT, int UP>
static __global__ void __launch_bounds__(256) batch_deep(const batch_args a) {
    using t = tr<TY>;
    static_assert(UP != 1 && !(t::HALF && with_min(TY)), "no such product");
    constexpr int NC = NT*32, RB = 32*m5r_bytes_dev(TY);
    const int e = blockIdx.y, tile = (a.across ? blockIdx.z : blockIdx.x)*(UP == 2 ? 1 : 2), b0 = a.bounds ? a.bounds[e] : 0, b1 = a.bounds ? a.bounds[e + 1] : a.n;
    const int at = (b0 & ~7) + (a.across ? blockIdx.x : blockIdx.z)*NC;
    if (at >= b1 || b0 >= b1) return;
    __shared__ __align__(16) uint8_t lut[t::LUT + 16];
    __shared__ __align__(16) uint8_t W[64*IQ_ROW > NC*32*4*(UP > 0) ? 64*IQ_ROW : NC*32*4*(UP > 0)];
    __shared__ float4 S[8][32];                            // [32 weights][16 rows of the 64, then row % 8]: scales of that row and of the one 8 further, then those of the next 16 weights, or the offsets
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int id = a.xmap ? a.xmap[e] : e;
    const int64_t pitch = UP == 0 && a.pitch ? a.pitch : a.cols, part = UP == 0 && a.pitch ? e : 0;
    const char *w = (a.addr ? a.addr[id] + a.off : a.w + (uint64_t)id*a.stride) + (uint64_t)tile*(pitch/256)*RB;
    const uint64_t second = UP == 2 ? a.glu : (uint64_t)(pitch/256)*RB;
    fill<TY>(lut, threadIdx.x, 256);
    __syncthreads();
    const int mt = warp & 1, nt = warp >> 1, r0 = lane >> 2, k4 = lane & 3;       // 2 x 4 warps: 16 rows of each half of the block x 8*NT columns each
    const int8_t *q[NT]; const float2 *s[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) { const int64_t g = min(at/8 + nt + 4*i, (a.n - 1)/8)*8; q[i] = a.q + g*pitch + part*(a.cols/64)*512 + lane*16; s[i] = a.s + g*(pitch/32) + part*(a.cols/32)*8 + 2*k4; }
    const bool none = at + nt*8 >= b1;
    float acc[NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int m = 0; m < 2; ++m) acc[i][m][0] = acc[i][m][1] = acc[i][m][2] = acc[i][m][3] = 0.0f;
    const uint32_t zero = __float_as_uint(IQ_START);
    for (int r = 0; r < a.cols/256; ++r, w += RB) {
        for (int m = 0; m < 2; ++m) {
            uint4 v[2]; float f0, f1, mn;
            const char *const rec = w + m*second;
            switch (warp) {
            IQ_B(0) IQ_B(1) IQ_B(2) IQ_B(3) IQ_B(4) IQ_B(5) IQ_B(6) default: dec<TY, 7>(rec, lane, lut, v, f0, f1, mn);
            }
            uint4 *const o = (uint4 *)(W + (m*32 + lane)*IQ_ROW) + 2*warp;
            o[0] = v[0]; o[1] = v[1];
            float *const f = (float *)&S[warp][m*16 + (lane >> 4)*8 + (lane & 7)] + ((lane >> 3) & 1);
            f[0] = f0; if (t::HALF) f[2] = f1; else if (with_min(TY)) f[2] = mn;
        }
        __syncthreads();
        const uint8_t *const W0 = W + (mt*16 + r0)*IQ_ROW + 4*k4;
        uint4 z[NT];
        if (!none)
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (!(b & 1))
#pragma unroll
                for (int i = 0; i < NT; ++i) z[i] = *(const uint4 *)(q[i] + (r*4 + b/2)*512);
            float4 y[NT];
#pragma unroll
            for (int i = 0; i < NT; ++i) y[i] = *(const float4 *)(s[i] + (r*8 + b)*8);
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const float4 f = S[b][m*16 + mt*8 + r0];
                const uint32_t *const w0 = (const uint32_t *)(W0 + m*32*IQ_ROW + 32*b), *const w8 = (const uint32_t *)(W0 + (m*32 + 8)*IQ_ROW + 32*b);
                const auto fold = [&](int i, const uint32_t (&c)[4], float s0, float s1, float t0, float t1) {
                    float *const o = acc[i][m];
                    o[0] = fmaf(fmaf(__uint_as_float(c[0]), s0, t0), y[i].x, o[0]); o[1] = fmaf(fmaf(__uint_as_float(c[1]), s0, t0), y[i].z, o[1]);
                    o[2] = fmaf(fmaf(__uint_as_float(c[2]), s1, t1), y[i].x, o[2]); o[3] = fmaf(fmaf(__uint_as_float(c[3]), s1, t1), y[i].z, o[3]);
                };
                if constexpr (t::HALF) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t a0 = w0[4*h], a1 = w8[4*h]; const float s0 = h ? f.z : f.x, s1 = h ? f.w : f.y, t0 = -IQ_START*s0, t1 = -IQ_START*s1;
#pragma unroll
                        for (int i = 0; i < NT; ++i) { uint32_t c[4]; mma16_from(c, a0, a1, (b & 1 ? h ? z[i].w : z[i].z : h ? z[i].y : z[i].x), zero); fold(i, c, s0, s1, t0, t1); }
                    }
                } else {
                    const uint32_t a0 = w0[0], a1 = w8[0], a2 = w0[4], a3 = w8[4]; const float t0 = -IQ_START*f.x, t1 = -IQ_START*f.y;
#pragma unroll
                    for (int i = 0; i < NT; ++i) { uint32_t c[4]; mma32_from(c, a0, a1, a2, a3, b & 1 ? z[i].z : z[i].x, b & 1 ? z[i].w : z[i].y, zero); fold(i, c, f.x, f.y, t0, t1); }
                }
                if constexpr (with_min(TY)) {
#pragma unroll
                    for (int i = 0; i < NT; ++i) { float *const o = acc[i][m]; o[0] = fmaf(f.z, y[i].y, o[0]); o[1] = fmaf(f.z, y[i].w, o[1]); o[2] = fmaf(f.w, y[i].y, o[2]); o[3] = fmaf(f.w, y[i].w, o[3]); } }
            }
        }
        __syncthreads();
    }
    const auto outrow = [&](int p) { return (int64_t)(a.dst ? a.dst[p] : p); };
    if constexpr (UP <= 0) {
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = at + (nt + 4*i)*8 + 2*k4 + j;
                if (c < b0 || c >= b1) continue;
                if constexpr (UP == 0) {
                    float *const o = a.out + (outrow(c) + part*a.n)*a.rows + tile*32 + mt*16 + r0;
                    o[0] = acc[i][0][j]; o[8] = acc[i][0][2 + j]; o[32] = acc[i][1][j]; o[40] = acc[i][1][2 + j];
                } else {
                    const int d = a.dst[c], tok = d/9, rank = d - tok*9;
                    const float f = (rank < 8 ? a.weight[(int64_t)tok*8 + rank] : 1.0f/(1.0f + expf(-a.gate[tok])))*4294967296.0f;
                    unsigned long long *const o = (unsigned long long *)a.sum + (int64_t)tok*a.rows + tile*32 + mt*16 + r0;
                    atomicAdd(o, (unsigned long long)__float2ll_rn(acc[i][0][j]*f)); atomicAdd(o + 8, (unsigned long long)__float2ll_rn(acc[i][0][2 + j]*f));
                    atomicAdd(o + 32, (unsigned long long)__float2ll_rn(acc[i][1][j]*f)); atomicAdd(o + 40, (unsigned long long)__float2ll_rn(acc[i][1][2 + j]*f));
                }
            }
    } else {
        float *const F = (float *)W;                       // [column][row]
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float *o = F + ((nt + 4*i)*8 + 2*k4 + j)*32 + mt*16 + r0;
                o[0] = silu(acc[i][0][j])*acc[i][1][j]; o[8] = silu(acc[i][0][2 + j])*acc[i][1][2 + j];
            }
        __syncthreads();
        for (int c = warp; c < NC && at + c < b1; c += 8) {
            if (at + c < b0) continue;
            const float v = F[c*32 + lane];
            float m = fabsf(v);
#pragma unroll
            for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
            const float r = m > 0.0f ? 127.0f/m : 0.0f, d = m*(1.0f/127.0f);
            const int k = tile*32 + lane;
            a.out8[tiled_word(at + c, k >> 2, a.rows)*4 + (k & 3)] = (int8_t)__float2int_rn(v*r);
            if (lane == 0) a.outs[tiled_scale(at + c, tile, a.rows)] = make_float2(d, 0.0f);
        }
    }
}
#undef IQ_B
#endif

// `batch`, or `batch_deep` when its blocks, twice as tall, are still enough for the card.  Same bits.
template <int TY, int NT, int UP> static void batch_best(const batch_args &a, int n, int cols, cudaStream_t st) {
#ifndef __HIP_PLATFORM_AMD__
    if constexpr (UP != 1) {
        const int tiles = a.rows/(UP == 2 ? 32 : 64), groups = (cols + NT*32 - 1)/(NT*32), from = m5iq_deep_from();
        if (from && a.rows % 64 == 0 && (UP == 2 || tiles*groups*n >= from)) { batch_deep<TY, NT, UP><<<a.across ? dim3(groups, n, tiles) : dim3(tiles, n, groups), 256, 0, st>>>(a); return; }
    }
#endif
    batch_go<TY, NT, UP>(a, n, cols, st);
}

// BF16 times a prompt: 32 rows of p[0] a grid.x, 8 columns a grid.y, the blocks and the order of the sums of dense_bf16, so
// its bits.  The activations stay in registers while the rows pass, 4 at a time: dense_bf16<8> had no room for them there.
static __global__ void __launch_bounds__(384, 1) batch_bf16(const dense_args a) {
    enum { NC = 8, H = 4 };
    __shared__ float f[12][32];
    const part &p = a.p[0];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5, tile = blockIdx.x*32, col0 = blockIdx.y*NC;
    const int lanes = min(32, p.rows - tile);              // the last tile may be short
    const uint4 *const w = (const uint4 *)(p.w + (int64_t)tile*a.cols*2);
    float4 y[NC][2];
    const auto read = [&](int r) {
#pragma unroll
        for (int k = 0; k < NC; ++k) { const float4 *const z = (const float4 *)(p.x + (int64_t)min(col0 + k, a.T - 1)*a.cols) + r*64 + 2*lane; y[k][0] = z[0]; y[k][1] = z[1]; }
    };
    read(warp);
    for (int row = 0; row < lanes; row += H) {
        float v[H*NC];
#pragma unroll
        for (int i = 0; i < H*NC; ++i) v[i] = 0.0f;
        if (row && a.nrec > nw) read(warp);
        for (int r = warp;;) {
            const uint4 *const z = w + (r*32 + lane)*lanes + row;
#pragma unroll
            for (int i = 0; i < H; ++i) {
                const uint4 u = z[min(i, lanes - 1 - row)];
#pragma unroll
                for (int k = 0; k < NC; ++k)
                    v[i*NC + k] = fmaf(__uint_as_float(u.x << 16), y[k][0].x, fmaf(__uint_as_float(u.x & 0xFFFF0000u), y[k][0].y, fmaf(__uint_as_float(u.y << 16), y[k][0].z, fmaf(__uint_as_float(u.y & 0xFFFF0000u), y[k][0].w,
                                  fmaf(__uint_as_float(u.z << 16), y[k][1].x, fmaf(__uint_as_float(u.z & 0xFFFF0000u), y[k][1].y, fmaf(__uint_as_float(u.w << 16), y[k][1].z, fmaf(__uint_as_float(u.w & 0xFFFF0000u), y[k][1].w, v[i*NC + k]))))))));
            }
            if ((r += nw) >= a.nrec) break;
            read(r);
        }
        // sum over the lanes, halves of the values swapped each time: lane l ends with value l
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int j = 0; j < o; ++j) {
                const bool up = lane & o;
                const float keep = up ? v[j + o] : v[j], give = up ? v[j] : v[j + o];
                v[j] = keep + __shfl_xor_sync(0xFFFFFFFFu, give, o);
            }
        f[warp][lane] = v[0];
        __syncthreads();
        const int i = lane/NC, k = lane % NC;
        if (warp == 0 && row + i < lanes && col0 + k < a.T) {
            float x = f[0][lane];
            for (int j = 1; j < nw; ++j) x += f[j][lane];
            p.out[(int64_t)(col0 + k)*p.rows + tile + row + i] = x;
        }
        __syncthreads();
    }
}

// The same for IQ_BF_ROWS rows a grid.x, kept in shared memory while IQ_BF_COLS columns pass: batch_bf16 reads the matrix
// again for every 8 columns.  Its time went into the exchanges between lanes, 31 for 32 values: here 8 lanes share a value,
// each adds four leaves of the tree of sums itself, in the order of that tree, and 14 exchanges serve 64 values.  Same bits.
#ifndef __HIP_PLATFORM_AMD__
#define IQ_BF_ROWS 16
#else
#define IQ_BF_ROWS 8                                       // 48 KiB for 3072 columns: a Radeon block has 64, not 96
#endif
#define IQ_BF_COLS 64
static __global__ void __launch_bounds__(384, 1) batch_bf16_kept(const dense_args a) {
    enum { NC = 2, H = 8 };
    extern __shared__ __align__(16) uint4 bf_smem[];
    __shared__ float f[12][32][NC];
    const part &p = a.p[0];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5, first = blockIdx.x*IQ_BF_ROWS, tile = first & ~31;
    const int g = lane & 7, q = lane >> 3;
    const int lanes = min(32, p.rows - tile), rows = min(IQ_BF_ROWS, p.rows - first);
    const uint4 *const w = (const uint4 *)(p.w + (int64_t)tile*a.cols*2) + (warp*32 + lane)*lanes + (first - tile);
    uint4 *const mine = bf_smem + warp*32*IQ_BF_ROWS;
    for (int i = 0; i < rows; ++i) mine[i*32 + lane] = w[i];
    __syncwarp();
    for (int col0 = blockIdx.y*IQ_BF_COLS, end = min(col0 + IQ_BF_COLS, a.T); col0 < end; col0 += 8) {
        float4 y[NC][4][2];
#pragma unroll
        for (int k = 0; k < NC; ++k) {
            const float4 *const z = (const float4 *)(p.x + (int64_t)min(col0 + q*NC + k, a.T - 1)*a.cols) + warp*64 + 2*g;
#pragma unroll
            for (int j = 0; j < 4; ++j) { y[k][j][0] = z[16*j]; y[k][j][1] = z[16*j + 1]; }
        }
        for (int row = 0; row < rows; row += H) {
            float v[H*NC];
#pragma unroll
            for (int i = 0; i < H; ++i) {
                const uint4 *const m = mine + min(row + i, rows - 1)*32 + g;
                float c[4][NC];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 u = m[8*j];
#pragma unroll
                    for (int k = 0; k < NC; ++k)
                        c[j][k] = fmaf(__uint_as_float(u.x << 16), y[k][j][0].x, fmaf(__uint_as_float(u.x & 0xFFFF0000u), y[k][j][0].y, fmaf(__uint_as_float(u.y << 16), y[k][j][0].z, fmaf(__uint_as_float(u.y & 0xFFFF0000u), y[k][j][0].w,
                                  fmaf(__uint_as_float(u.z << 16), y[k][j][1].x, fmaf(__uint_as_float(u.z & 0xFFFF0000u), y[k][j][1].y, fmaf(__uint_as_float(u.w << 16), y[k][j][1].z, fmaf(__uint_as_float(u.w & 0xFFFF0000u), y[k][j][1].w, 0.0f))))))));
                }
#pragma unroll
                for (int k = 0; k < NC; ++k) v[i*NC + k] = (c[0][k] + c[2][k]) + (c[1][k] + c[3][k]);
            }
#pragma unroll
            for (int o = 4; o; o >>= 1)
#pragma unroll
                for (int j = 0; j < o*NC; ++j) {
                    const bool up = lane & o;
                    const float keep = up ? v[j + o*NC] : v[j], give = up ? v[j] : v[j + o*NC];
                    v[j] = keep + __shfl_xor_sync(0xFFFFFFFFu, give, o);
                }
            __syncthreads();
            f[warp][lane][0] = v[0]; f[warp][lane][1] = v[1];
            __syncthreads();
            if (warp == (row/H) % nw && row + g < rows)
#pragma unroll
                for (int k = 0; k < NC; ++k) {
                    const int c = col0 + q*NC + k;
                    if (c >= a.T) continue;
                    float x = f[0][lane][k];
                    for (int j = 1; j < nw; ++j) x += f[j][lane][k];
                    p.out[(int64_t)c*p.rows + first + row + g] = x;
                }
        }
    }
}

}  // namespace m5iq
