// Muse Glimmer engine: GPU data formats and activation quantisation.
//
// The few-row and wide INT8 matrix kernels of this directory are derived from the
// MIT-licensed ggml CUDA backend (mmq-few.cu, mmq-g256.cu, quantize.cu, fast-topk.cuh)
// of our llama.cpp branch.  Copyright (c) 2023-2026 The ggml authors, see licenses/.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

#ifndef GL_AMD
#define GL_ORDER()              // Radeon only: rocm/glimmer/prims.cuh
#define GL_NOW(v)
#endif
#define GL_EMBD   6656
#define GL_FF     19968
#define GL_VOCAB  202048
#define GL_NHEAD  32
#define GL_HDIM   128
#define GL_QDIM   4096
#define GL_WINDOW 2048
#define GL_RING   4096          // cells of a local ring: window + largest batch
#ifndef GL_TREE
#define GL_TREE   24            // rows of a decode pass, root + tree nodes: 16, 24 or 32
#endif
#ifndef GL_ROWS
#ifdef GL_AMD
#define GL_ROWS   GL_TREE
#else
#define GL_ROWS   32            // the most rows of a pass: a passage copied from the text, in one line
#endif
#endif
#define GL_CG     (GL_ROWS/8)   // column groups in the few-row activation layout
#define GL_TCG    (GL_TREE/8)   // those of a tree
#define GL_BLOCK  16            // positions of a draft block, also the longest accepted path
#define GL_MAXB   2048          // largest prefill batch
#define GL_MAXB_SMALL 1280      // the same with small buffers: reads 1.5% slower, 0.25 GiB less
#define GL_MAXB_LOW   1152      // the same with low-bit weights, for a card of 12 GB: 6 columns of blocks (low.cuh)
#define GL_Q4V    80            // bytes of a Q4_1 vector of 128 values

// Packed Q4_K.  Every 256-value block of this model has one scale and one min, so a block
// needs 134 bytes instead of 144, without changing a value.  A record holds 16 rows x 256
// columns in the order the MMA lanes read them:
//   int4 w[4][32]   lane 4*g+t: {row g bytes 32j+4t.., row g bytes 32j+16+4t.., same two for row g+8}
//   half2 dm[16]    d and dmin of the rows
//   uint16 sc[16]   scale | min << 8
#define GL_REC       2144
#define GL_REC_HDR   2048
#define GL_TILE      16
// Plain Q4_K, 8 scales and 8 mins per block, for the tensors that need them.  Same order of the
// values, then the 16 header bytes of the 16 blocks as they are in the file (d, dmin, 6-bit fields).
#define GL_REC8      2304

// Few-row activations, per unit of 256 values and group of 8 columns:
//   int4 q[4][32]     lane 4*g+t, step j: sub-blocks 2j and 2j+1 of column g
//   half d[4][8][2]   lane t: d * GL_DUP of the 8 sub-blocks for columns 2t, 2t+1
//   float s[8]        sums d*q of the columns
// d is rounded to a half first and the values are quantised with the rounded one.
#define GL_Y_INT4    138
#define GL_DUP       256.0f
// Wide activations: the same q order (int2 q[8][32]) and one float2 {d, d*sum} per unit and column.
#define GL_YW_INTS   512

struct gl_params {              // per-pass parameters, in one small copy
    int      pos0;              // position of row 0
    int      n;                 // rows in use
    int      n_acc;             // rows to commit from the previous pass
    int      pos_acc;           // position of the first committed row
    int      tok[GL_ROWS];
    int      depth[GL_ROWS];    // position = pos0 + depth
    uint32_t anc[GL_ROWS];      // rows of this pass that a row sees
    int      acc[GL_ROWS];      // rows to commit, in position order
};

struct gl_ywide { int *q; float2 *s; int nunits; };

template <int N> static __device__ __forceinline__ float gl_lane_sum(float v) { // over groups of N lanes
#pragma unroll
    for (int o = N/2; o; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}
template <int N> static __device__ __forceinline__ float gl_lane_max(float v) {
#pragma unroll
    for (int o = N/2; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}
static __device__ __forceinline__ uint32_t gl_pack4(int a, int b, int c, int d) {
    return (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((uint32_t)d << 24);
}

// 8 consecutive floats of a lane, aligned to 32 bytes
static __device__ __forceinline__ void gl_ld8(float (&v)[8], const float *p) {
    const float4 a = ((const float4 *)p)[0], b = ((const float4 *)p)[1];
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
static __device__ __forceinline__ void gl_st8(float *p, const float (&v)[8]) {
    ((float4 *)p)[0] = make_float4(v[0], v[1], v[2], v[3]);
    ((float4 *)p)[1] = make_float4(v[4], v[5], v[6], v[7]);
}

// A warp quantises one unit of 256 values of column col, lane l holds the values 8l .. 8l+7.
// sub: also the sum d*q of each sub-block, [unit][col][sub-block], as gl_glu leaves them.
static __device__ __forceinline__ void gl_quant_few(const float (&v)[8], int4 *y, int unit, int col, float *sub = nullptr) {
    const int l = threadIdx.x & 31, s = l >> 2, m = l & 3, g = col & 7;
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) a = fmaxf(a, fabsf(v[i]));
    a = gl_lane_max<4>(a);
    const half dh = __float2half_rn(a*(GL_DUP/127.0f));
    const float d = __half2float(dh)*(1.0f/GL_DUP), inv = d == 0.0f ? 0.0f : 1.0f/d;
    int q[8], isum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { q[i] = max(-127, min(127, (int)roundf(v[i]*inv))); isum += q[i]; }
    const float sum = gl_lane_sum<32>(d*(float)isum);
    int4 *yg = y + (unit*GL_CG + (col >> 3))*GL_Y_INT4;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int w = 2*m + e;
        ((uint32_t *)(yg + (s >> 1)*32 + 4*g + (w & 3)))[2*(s & 1) + (w >> 2)] = gl_pack4(q[4*e], q[4*e+1], q[4*e+2], q[4*e+3]);
    }
    if (m == 0) ((half *)(yg + 128 + 2*(g >> 1)))[2*s + (g & 1)] = dh;
    if (l == 0) ((float *)(yg + 136))[g] = sum;
    if (sub) {
        const float p = d*gl_lane_sum<4>((float)isum);
        if (m == 0) sub[(unit*GL_CG*8 + col)*8 + s] = p;
    }
}

// sub: also the integer sums of the sub-blocks, 64*hi + lo, bytes [group][unit][col][lo 0-3, hi 0-3, lo 4-7, hi 4-7]:
// gl_read multiplies them by the mins with the same instruction as the values.
static __device__ __forceinline__ void gl_quant_wide(const float (&v)[8], const gl_ywide &y, int unit, int col, signed char *sub = nullptr) {
    const int l = threadIdx.x & 31, s = l >> 2, m = l & 3, n = col & 7;
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) a = fmaxf(a, fabsf(v[i]));
    a = gl_lane_max<32>(a);
    const float inv = a == 0.0f ? 0.0f : 127.0f/a, d = a/127.0f;
    int q[8], isum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { q[i] = max(-127, min(127, (int)rintf(v[i]*inv))); isum += q[i]; }
    const float sum = d*gl_lane_sum<32>((float)isum);
    const int64_t b = (int64_t)(col >> 3)*y.nunits + unit;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int w = 2*m + e;
        y.q[b*GL_YW_INTS + (s*32 + 4*n + (w & 3))*2 + (w >> 2)] = (int)gl_pack4(q[4*e], q[4*e+1], q[4*e+2], q[4*e+3]);
    }
    if (l == 0) y.s[b*8 + n] = make_float2(d, sum);
    if (sub) {
        const int p = (int)gl_lane_sum<4>((float)isum), hi = (p + 32) >> 6;
        signed char *o = sub + b*128 + n*16 + (s >> 2)*8 + (s & 3);
        if (m == 0) { o[0] = (signed char)(p - 64*hi); o[4] = (signed char)hi; }
    }
}

struct gl_yout { int4 *few; gl_ywide wide; };
template <bool WIDE, bool SUB = false>
static __device__ __forceinline__ void gl_quant(const float (&v)[8], const gl_yout &y, int unit, int col, void *sub = nullptr) {
    if constexpr (WIDE) gl_quant_wide(v, y.wide, unit, col, SUB ? (signed char *)sub : nullptr);
    else                gl_quant_few(v, y.few, unit, col, SUB ? (float *)sub : nullptr);
}

// Q4_K blocks (144 bytes) -> records.  Block: one tile, 8 warps of units.
static __global__ void gl_pack(const char *__restrict__ x, char *__restrict__ rec, int nunits, int *fail) {
    const int tile = blockIdx.x, l = threadIdx.x & 31, g = l >> 2, t = l & 3;
    for (int u = threadIdx.x >> 5; u < nunits; u += blockDim.x >> 5) {
        const char *r0 = x + ((int64_t)(tile*16 + g)*nunits + u)*144;
        const char *r1 = r0 + (int64_t)8*nunits*144;
        char *o = rec + ((int64_t)tile*nunits + u)*GL_REC;
        for (int j = 0; j < 4; ++j) {
            const uint32_t *a = (const uint32_t *)(r0 + 16 + 32*j), *b = (const uint32_t *)(r1 + 16 + 32*j);
            ((uint4 *)o)[j*32 + l] = make_uint4(a[t], a[t + 4], b[t], b[t + 4]);
        }
        if (t < 2) {
            const uint32_t *h = (const uint32_t *)(t ? r1 : r0);
            const uint32_t d = h[1] & 0x3F, m = h[2] & 0x3F;
            // all 8 scales and mins equal: the 4 low ones, then the split bits of the 4 high ones
            const uint32_t ed = (d | ((d >> 4) << 6))*0x01010101u, em = (m | ((m >> 4) << 6))*0x01010101u;
            const uint32_t el = ((d & 15) | ((m & 15) << 4))*0x01010101u;
            if (h[1] != ed || h[2] != em || h[3] != el) *fail = 1;
            ((uint32_t *)(o + GL_REC_HDR))[g + 8*t] = h[0];
            ((uint16_t *)(o + GL_REC_HDR + 64))[g + 8*t] = (uint16_t)(d | (m << 8));
        }
    }
}

// a and b of a row: value = a*q - b
static __device__ __forceinline__ float2 gl_rec_ab(const char *hdr, int row) {
    const float2 dm = __half22float2(((const half2 *)hdr)[row]);
    const uint32_t sc = ((const uint16_t *)(hdr + 64))[row];
    return make_float2(dm.x*(float)(sc & 0xFF), dm.y*(float)(sc >> 8));
}

// The same for GL_REC8.
static __global__ void gl_pack8(const char *__restrict__ x, char *__restrict__ rec, int nunits) {
    const int tile = blockIdx.x, l = threadIdx.x & 31, g = l >> 2, t = l & 3;
    for (int u = threadIdx.x >> 5; u < nunits; u += blockDim.x >> 5) {
        const char *r0 = x + ((int64_t)(tile*16 + g)*nunits + u)*144;
        const char *r1 = r0 + (int64_t)8*nunits*144;
        char *o = rec + ((int64_t)tile*nunits + u)*GL_REC8;
        for (int j = 0; j < 4; ++j) {
            const uint32_t *a = (const uint32_t *)(r0 + 16 + 32*j), *b = (const uint32_t *)(r1 + 16 + 32*j);
            ((uint4 *)o)[j*32 + l] = make_uint4(a[t], a[t + 4], b[t], b[t + 4]);
        }
        if (t < 2) ((uint4 *)(o + GL_REC_HDR))[g + 8*t] = *(const uint4 *)(t ? r1 : r0);
    }
}

// Header of a plain block: 4 scales or mins to a word, one per byte.
struct gl_hdr8 { float2 dm; uint32_t sc[2], mn[2]; };
static __device__ __forceinline__ gl_hdr8 gl_hdr8_of(const uint4 &h) {
    gl_hdr8 r;
    r.dm = __half22float2(*(const half2 *)&h.x);
    r.sc[0] = h.y & 0x3F3F3F3Fu; r.sc[1] = (h.w & 0x0F0F0F0Fu) | ((h.y >> 2) & 0x30303030u);
    r.mn[0] = h.z & 0x3F3F3F3Fu; r.mn[1] = ((h.w >> 4) & 0x0F0F0F0Fu) | ((h.z >> 2) & 0x30303030u);
    return r;
}
static __device__ __forceinline__ gl_hdr8 gl_rec_hdr8(const char *hdr, int row) { return gl_hdr8_of(((const uint4 *)hdr)[row]); }
static __device__ __forceinline__ int gl_byte(const uint32_t (&w)[2], int s) { return (w[s >> 2] >> (8*(s & 3))) & 0xFF; }
