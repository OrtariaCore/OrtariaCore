// The products of low.cuh for GeForce 5000: the kernels that write a few rows are those from before the records of low.h, whose
// blocks are small, two on a processor.  They were 10% faster on an RTX 5070.  The kernel that reads is that of low.cuh, but for
// the way it takes a unit: a warp decodes its 16 rows through shared memory, once for all the columns of the block.
//
// The tables and block formats come from the MIT-licensed ggml.  Copyright (c) 2023-2026 The ggml authors, see licenses/.
#pragma once
#include "low.cuh"
#include "low32.h"

namespace gl32 {
#define GL_LUT32 8192           // bytes of the largest table
#define GL_LROW 272             // bytes of a row of 256 decoded values: 16 more keep the banks apart

static __device__ __forceinline__ void gl_low_fill(uint8_t *lut, int type, int id, int nt) {
    if (type == GL_2XXS || type == GL_2XS || type == GL_2S) {
        const uint64_t *const g = type == GL_2XXS ? iq2xxs_grid : type == GL_2XS ? iq2xs_grid : iq2s_grid;
        for (int i = id; i < gl_low_lut(type)/8; i += nt) ((uint64_t *)lut)[i] = g[i];
    } else if (gl_low_lut(type)) {
        const uint32_t *const g = type == GL_1S ? iq1s_grid_gpu : type == GL_3XXS ? iq3xxs_grid : iq3s_grid;
        for (int i = id; i < gl_low_lut(type)/4; i += nt) ((uint32_t *)lut)[i] = g[i];
    }
}

// Blocks of the file -> records.  Block: 32 rows, a lane a row, 8 warps of units.
template <int TY> static __global__ void gl_low_pack(const uint8_t *__restrict__ x, uint8_t *__restrict__ rec, int nunits) {
    const int tile = blockIdx.x, lane = threadIdx.x & 31;
    for (int u = threadIdx.x >> 5; u < nunits; u += blockDim.x >> 5)
        gl_low_pack_row<TY>(x + ((int64_t)(tile*32 + lane)*nunits + u)*gl_low_bytes(TY), rec + ((int64_t)tile*nunits + u)*gl_lt<TY>::REC, lane);
}

// The decoded rows of a warp: put by the lanes, one row each, then taken as fragments, w[row][32 bytes], strides in bytes.
struct gl_low_rows { uint8_t *w; int stride; float *f; };           // f[2][32]: scales of the halves, or scale and min
template <int TY> static __device__ __forceinline__ void gl_low_put(const gl_low_rows &R, const gl_lraw &raw, uint32_t d, float unit, const uint8_t *lut, int lane) {
    typedef gl_lt<TY> T;
    const gl_lval v = gl_low_dec<TY>(raw, lut);
    uint4 *const o = (uint4 *)(R.w + lane*R.stride);
    o[0] = make_uint4(v.v[0], v.v[1], v.v[2], v.v[3]); o[1] = make_uint4(v.v[4], v.v[5], v.v[6], v.v[7]);
    const float2 h = __half22float2(*(const half2 *)&d);
    const float s = h.x*(unit*T::UNIT);
    R.f[lane] = s*(float)v.k[0];
    if (T::HALF) R.f[32 + lane] = s*(float)v.k[1];
    if (T::MINS) R.f[32 + lane] = -h.y*unit*(float)v.mn;
}
template <int TY> static __device__ __forceinline__ uint32_t gl_low_d(const uint8_t *rec, int lane) {
    typedef gl_lt<TY> T;
    return T::MINS ? ((const uint32_t *)(rec + T::D))[lane] : ((const uint16_t *)(rec + T::D))[lane];
}
// Rows 16*mt + g and + 8 of a warp as the tensor cores take them, and their product with a group of 8 columns: the products
// are exact, a result is rounded when the scale of the row is applied and when it is added.
struct gl_low_frag { uint32_t a[4]; float f[2], fb[2], e[2], eb[2]; };
template <int TY> static __device__ __forceinline__ gl_low_frag gl_low_take(const gl_low_rows &R, int mt, int lane) {
    typedef gl_lt<TY> T;
    gl_low_frag x;
    const int r = 16*mt + (lane >> 2);
    const uint32_t *const w = (const uint32_t *)(R.w + r*R.stride + 4*(lane & 3)), *const w8 = (const uint32_t *)((const uint8_t *)w + 8*R.stride);
    x.a[0] = w[0]; x.a[1] = w8[0]; x.a[2] = w[4]; x.a[3] = w8[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        x.f[i] = R.f[r + 8*i]; x.fb[i] = -x.f[i]*GL_MBASEF;
        if (T::HALF || T::MINS) { x.e[i] = R.f[32 + r + 8*i]; x.eb[i] = -x.e[i]*GL_MBASEF; }
    }
    return x;
}
template <int TY> static __device__ __forceinline__ void gl_low_mul(float (&acc)[4], const gl_low_frag &x, int2 q, float dy0, float dy1) {
    typedef gl_lt<TY> T;
    int C[4], E[4];
    if constexpr (T::HALF) { gl_mma16(C, x.a[0], x.a[1], q.x, GL_MBASE); gl_mma16(E, x.a[2], x.a[3], q.y, GL_MBASE); }
    else gl_mma_i8_base(C, x.a[0], x.a[1], x.a[2], x.a[3], q.x, q.y);
    if constexpr (T::MINS) gl_mma_i8_base(E, 0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u, q.x, q.y);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        float v = fmaf(x.f[l >> 1], __int_as_float(C[l]), x.fb[l >> 1]);
        if constexpr (T::HALF || T::MINS) v += fmaf(x.e[l >> 1], __int_as_float(E[l]), x.eb[l >> 1]);
        acc[l] = fmaf(v, l & 1 ? dy1 : dy0, acc[l]);
    }
}

// ---- a few rows of activations ------------------------------------------------------------------
struct gl_low_seg { const char *w; float *dst; int ntiles, type; };         // tiles of 32 rows
struct gl_low_args { gl_low_seg s[4]; int nseg; const int4 *y; int nunits, parts; gl_mats out; };
template <bool GLU> struct gl_low_mem { uint8_t lut[GLU ? 2 : 1][GL_LUT32], w[32*GL_LROW]; float f[8][2][32]; };

// acc += 32 rows x nu units, for sub-block `warp` of every unit.
template <int TY, int NC>
static __device__ __forceinline__ void gl_low_run(float (&acc)[2][NC][4], const uint8_t *w, const int4 *y, int nu, const uint8_t *lut, const gl_low_rows &R, int warp, int lane) {
    struct in { gl_lraw r; uint32_t d; int2 q[NC]; uint32_t dy[NC]; } next;
    const int t = lane & 3;
    const auto ask = [&](int u) {
        const uint8_t *const rec = w + (int64_t)u*gl_lt<TY>::REC;
        next.r = gl_low_load<TY>(rec, warp, lane); next.d = gl_low_d<TY>(rec, lane);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int4 *const yc = y + (u*GL_CG + c)*GL_Y_INT4;
            next.q[c] = ((const int2 *)(yc + (warp >> 1)*32 + lane))[warp & 1];
            next.dy[c] = ((const uint32_t *)(yc + 128))[t*8 + warp];
        }
    };
    ask(0);
#pragma unroll 1
    for (int u = 0; u < nu; ++u) {
        const in now = next;
        if (u + 1 < nu) ask(u + 1);                             // its wait is hidden behind this unit
        gl_low_put<TY>(R, now.r, now.d, 1.0f/GL_DUP, lut, lane);
        GL_WARP_SYNC();
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const gl_low_frag x = gl_low_take<TY>(R, mt, lane);
#pragma unroll
            for (int c = 0; c < NC; ++c) { const float2 dy = __half22float2(*(const half2 *)&now.dy[c]); gl_low_mul<TY>(acc[mt][c], x, now.q[c], dy.x, dy.y); }
        }
        GL_WARP_SYNC();
    }
}
// Sums of the 8 warps -> warp 0, in a fixed order.  buf: 4*N*32 floats.
template <int N> static __device__ __forceinline__ void gl_low_sum(float *v, float *buf, int warp, int lane) {
#pragma unroll
    for (int o = 4; o; o >>= 1) {
        __syncthreads();
        if (warp >= o && warp < 2*o)
#pragma unroll
            for (int i = 0; i < N; ++i) buf[((warp - o)*N + i)*32 + lane] = v[i];
        __syncthreads();
        if (warp < o)
#pragma unroll
            for (int i = 0; i < N; ++i) v[i] += buf[(warp*N + i)*32 + lane];
    }
}
// A block computes 32 rows x 8*NC columns, a warp one sub-block of each unit.  parts: the units in that many shares, whose sums
// the next kernel adds, dst[part][col][row] (gl_resid).  GLU: s[0] is up and s[1] the gate, silu(gate)*up is quantised for
// the down matrix (gl_glu_out).
template <int NC, bool GLU>
static __global__ void __launch_bounds__(256, 2) gl_low_few(const gl_low_args a) {
    __shared__ __align__(16) char smem[sizeof(gl_low_mem<GLU>)];
    gl_low_mem<GLU> &M = *(gl_low_mem<GLU> *)smem;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int tile = blockIdx.x, sg = 0, part = 0;
    if (a.parts > 1) { part = tile/a.s[0].ntiles; tile %= a.s[0].ntiles; }
    else if (!GLU) while (sg < a.nseg - 1 && tile >= a.s[sg].ntiles) tile -= a.s[sg++].ntiles;
    const int nu = a.nunits/a.parts, first = part*nu;
    const gl_low_rows R = {M.w + 32*warp, GL_LROW, M.f[warp][0]};
    float acc[GLU ? 2 : 1][2][NC][4] = {};
#pragma unroll
    for (int m = 0; m < (GLU ? 2 : 1); ++m) gl_low_fill(M.lut[m], a.s[sg + m].type, threadIdx.x, 256);
    __syncthreads();
#pragma unroll
    for (int m = 0; m < (GLU ? 2 : 1); ++m) {
        const gl_low_seg &s = a.s[sg + m];
        gl_low_as(s.type, [&](auto ty) {
            constexpr int TY = decltype(ty)::value;
            gl_low_run<TY, NC>(acc[m], (const uint8_t *)s.w + ((int64_t)tile*a.nunits + first)*gl_lt<TY>::REC, a.y + first*GL_CG*GL_Y_INT4, nu, M.lut[m], R, warp, lane);
        });
    }
    float *const buf = (float *)smem;
    constexpr int N = 2*NC*4;
    static_assert(4*N*32*4 <= (int)sizeof(M), "sums");
#pragma unroll
    for (int m = 0; m < (GLU ? 2 : 1); ++m) gl_low_sum<N>(&acc[m][0][0][0], buf, warp, lane);
    if constexpr (GLU) {                                        // rows 16 .. 31 to the second warp
        float two[2][NC][4];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < N; ++i) if (warp == 0) buf[i*32 + lane] = acc[i/(NC*4)][1][i/4 % NC][i & 3];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < N; ++i) two[i/(NC*4)][i/4 % NC][i & 3] = warp ? buf[i*32 + lane] : acc[i/(NC*4)][0][i/4 % NC][i & 3];
        __syncthreads();
        if (warp < 2) gl_glu_out<NC>(a.out, two, smem);
        else { __syncthreads(); __syncthreads(); __syncthreads(); }         // those of gl_glu_out
    } else {
        if (warp) return;
        const int64_t nrows = (int64_t)a.s[sg].ntiles*32;
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int l = 0; l < 4; ++l)
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) a.s[sg].dst[((int64_t)part*GL_ROWS + c*8 + 2*t + (l & 1))*nrows + tile*32 + 16*mt + g + 8*(l >> 1)] = acc[0][mt][c][l];
    }
}
// Maxima of the chunks of 64 tokens, for gl_topk.  A warp takes a chunk.
static __global__ void gl_low_max(const float *x, float *cmax, int ncols) {
    const int chunk = blockIdx.x*(blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (chunk >= GL_VOCAB/64) return;
    for (int c = 0; c < ncols; ++c) {
        const float2 v = ((const float2 *)(x + (int64_t)c*GL_VOCAB))[chunk*32 + lane];
        const float m = gl_lane_max<32>(fmaxf(v.x, v.y));
        if (lane == 0) cmax[c*(GL_VOCAB/64) + chunk] = m;
    }
}

// ---- wide batches ---------------------------------------------------------------------------------
template <bool GLU> struct gl_low_rmem {
    uint8_t lut[GLU ? 2 : 1][GL_LUT32];
    struct { int2 q[8][8][32]; float4 s[8][4]; } st[2];         // activations: 64 columns of a unit, and the next ones
    uint32_t w[8][32][8], k[8][32];                             // a warp: 2 sub-blocks x 16 rows, their values and scales
};
// A unit of 16 rows as the tensor cores take it.  k: for each sub-block, the scale of row g and the second one, or the min, then
// those of row g + 8, a byte each.
struct gl_low_store { uint4 a[8]; uint32_t k[8], d[2]; };
// What a lane reads of a unit: a row, and every second sub-block.
template <int TY> struct gl_low_ask { gl_lraw r[4]; uint32_t d[2]; };
template <int TY> static __device__ __forceinline__ void gl_low_get(gl_low_ask<TY> &x, const uint8_t *rec, int half, int lane) {
#pragma unroll
    for (int i = 0; i < 4; ++i) x.r[i] = gl_low_load<TY>(rec, 2*i + (lane >> 4), 16*half + (lane & 15));
#pragma unroll
    for (int i = 0; i < 2; ++i) x.d[i] = gl_low_d<TY>(rec, 16*half + (lane >> 2) + 8*i);
}
template <int TY> static __device__ __forceinline__ void gl_low_turn(gl_low_store &store, const gl_low_ask<TY> &x, const uint8_t *lut, uint32_t (*w)[8], uint32_t *k, int lane) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const gl_lval v = gl_low_dec<TY>(x.r[i], lut);
        ((uint4 *)w[lane])[0] = make_uint4(v.v[0], v.v[1], v.v[2], v.v[3]); ((uint4 *)w[lane])[1] = make_uint4(v.v[4], v.v[5], v.v[6], v.v[7]);
        k[lane] = ((uint32_t)v.k[0] & 255u) | ((uint32_t)(gl_lt<TY>::MINS ? v.mn : v.k[1]) & 255u) << 8;
        GL_WARP_SYNC();
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int r = 16*e + g;
            store.a[2*i + e] = make_uint4(w[r][t], w[r + 8][t], w[r][4 + t], w[r + 8][4 + t]);
            store.k[2*i + e] = k[r] | k[r + 8] << 16;
        }
        GL_WARP_SYNC();
    }
    store.d[0] = x.d[0]; store.d[1] = x.d[1];
}
// f += 16 rows x a unit x 64 columns, as gl_low_unit of low.cuh.  LAST: the record `next` takes the place of the unit.
template <int TY, bool LAST>
static __device__ __forceinline__ void gl_low_unit(float (*f)[4], gl_low_store &o, const uint8_t *next, int half, const int2 (*q)[8][32], const float4 (*y)[4], const uint8_t *lut, uint32_t (*w)[8], uint32_t *kw, int lane) {
    typedef gl_lt<TY> T;
    gl_low_ask<TY> n;
    if (LAST) gl_low_get<TY>(n, next, half, lane);
    const int t = lane & 3;
    int C[8][4], N[8][4];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint4 a = o.a[s];
        int k[2][2];
#pragma unroll
        for (int i = 0; i < 2; ++i) { k[i][0] = (int)(int8_t)(o.k[s] >> 16*i); k[i][1] = (int)(int8_t)(o.k[s] >> (16*i + 8)); }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int2 v = q[b][s][lane];
            int D[4] = {0, 0, 0, 0}, E[4] = {0, 0, 0, 0};
            if constexpr (T::HALF) { gl_mma16(D, a.x, a.y, v.x, 0); gl_mma16(E, a.z, a.w, v.y, 0); }
            else gl_mma_i8(D, a.x, a.y, a.z, a.w, v.x, v.y);
            if constexpr (T::MINS) gl_mma_i8(E, 0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u, v.x, v.y);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                C[b][l] = k[l >> 1][0]*D[l] + (s ? C[b][l] : 0);
                if constexpr (T::HALF) C[b][l] += k[l >> 1][1]*E[l];
                if constexpr (T::MINS) N[b][l] = k[l >> 1][1]*E[l] + (s ? N[b][l] : 0);
            }
        }
    }
    const float2 h0 = ::gl_low_d(o.d[0]), h1 = ::gl_low_d(o.d[1]);
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float4 v = y[b][t];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float2 h = l & 2 ? h1 : h0;
            const float dy = l & 1 ? v.z : v.x;
            f[b][l] = fmaf(h.x*T::UNIT*dy, (float)C[b][l], f[b][l]);
            if constexpr (T::MINS) f[b][l] = fmaf(-h.y*dy, (float)N[b][l], f[b][l]);
        }
    }
    if (LAST) gl_low_turn<TY>(o, n, lut, w, kw, lane);
}
// As gl_low_read of low.cuh: 128 rows x 192 columns a block, two warps on the two halves of a record.
template <bool GLU>
static __global__ void __launch_bounds__(256, 1) gl_low_read(const gl_low_rargs a) {
    constexpr int NB = GL_LCOLS/8, NQ = NB/8;
    extern __shared__ __align__(16) char smem[];
    gl_low_rmem<GLU> &M = *(gl_low_rmem<GLU> *)smem;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int nunits = a.y.nunits, steps = nunits*NQ, all = (a.ncols + 7)/8, nbc = (all + NB - 1)/NB, cb0 = blockIdx.x % nbc*NB;
    int tile = blockIdx.x/nbc*(GLU ? 4 : 8), sg = 0;            // the matrices have a multiple of 8 tiles: one for a block
    if (GLU) sg = warp >> 2; else while (tile >= 2*a.s[sg].npairs) tile -= 2*a.s[sg++].npairs;
    tile += GLU ? warp & 3 : warp;
    const int type = a.s[sg].type, half = tile & 1;
    const uint8_t *const lut = M.lut[GLU ? sg : 0];
    const uint8_t *const w = (const uint8_t *)a.s[sg].w + (int64_t)(tile >> 1)*nunits*32*gl_low_bytes(type);
    gl_low_store x;
    const auto load = [&](int k) {                              // 8 groups of columns, one a warp
        auto &d = M.st[k & 1];
        const int u = k/NQ, cb = cb0 + k % NQ*8 + warp;
        if (cb < all) {
            const int64_t c = (int64_t)cb*nunits + u;
            const uint4 *const q = (const uint4 *)(a.y.q + c*GL_YW_INTS);
#pragma unroll
            for (int i = 0; i < 4; ++i) gl_cp16((uint32_t)__cvta_generic_to_shared((uint4 *)d.q[warp] + i*32 + lane), q + i*32 + lane);
            if (lane < 4) gl_cp16((uint32_t)__cvta_generic_to_shared(&d.s[warp][lane]), a.y.s + c*8 + 2*lane);
        }
        gl_cp_commit();
    };
    float f[NB][4] = {};
    load(0);
    if (GLU) gl_low_fill(M.lut[sg], type, threadIdx.x & 127, 128); else gl_low_fill(M.lut[0], type, threadIdx.x, 256);
    gl_low_as(type, [&](auto ty) {                              // out of the loop, and gl_low_meet: see low.cuh
        constexpr int TY = decltype(ty)::value;
        gl_low_meet();
        gl_low_ask<TY> n;
        gl_low_get<TY>(n, w, half, lane);
        gl_low_turn<TY>(x, n, lut, M.w[warp], M.k[warp], lane);
#pragma unroll 1
        for (int u = 0; u < nunits; ++u) {
            const uint8_t *const next = w + (int64_t)min(u + 1, nunits - 1)*32*gl_low_bytes(TY);
#pragma unroll
            for (int i = 0; i < NQ; ++i) {
                const int k = u*NQ + i;
                gl_cp_wait<0>();
                gl_low_meet();                                  // step k is there, step k - 1 is no longer read
                if (k + 1 < steps) load(k + 1);
                if (cb0 + i*8 < all) {
                    if (i == NQ - 1) gl_low_unit<TY, true>(f + i*8, x, next, half, M.st[k & 1].q, M.st[k & 1].s, lut, M.w[warp], M.k[warp], lane);
                    else gl_low_unit<TY, false>(f + i*8, x, nullptr, half, M.st[k & 1].q, M.st[k & 1].s, lut, M.w[warp], M.k[warp], lane);
                } else if (i == NQ - 1) { gl_low_ask<TY> l; gl_low_get<TY>(l, next, half, lane); gl_low_turn<TY>(x, l, lut, M.w[warp], M.k[warp], lane); }
            }
        }
    });
    float *const z = (float *)smem;                             // the gate, [warp][group of columns][value][lane]
    if constexpr (GLU) {
        static_assert(4*NB*4*32*4 <= sizeof(M), "gate");
        __syncthreads();
        if (warp > 3)
#pragma unroll
            for (int i = 0; i < NB*4; ++i) z[((warp & 3)*NB*4 + i)*32 + lane] = f[i >> 2][i & 3];
        __syncthreads();
        if (warp > 3) return;
#pragma unroll
        for (int i = 0; i < NB*4; ++i) f[i >> 2][i & 3] *= gl_silu(z[(warp*NB*4 + i)*32 + lane]);
    }
    const int64_t nrows = (int64_t)a.s[sg].npairs*32;
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int64_t col = (cb0 + b)*8 + 2*t + l;
            if (col >= a.ncols) continue;
            float *const o = a.s[sg].dst + col*nrows + tile*16 + g;
            o[0] = f[b][l]; o[8] = f[b][2 + l];
        }
}
}
