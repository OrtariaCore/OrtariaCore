// Products with the low-bit weights of low.h, for a model whose matrices mix nine formats: any set of them in one launch, the
// format is chosen by the warp.  A warp multiplies the records as they lie, one group of values and signs a look-up, by the
// activations of layout.cuh, a few columns or a wide batch.
//
// The tables and block formats come from the MIT-licensed ggml.  Copyright (c) 2023-2026 The ggml authors, see licenses/.
#pragma once
#include "iq3.cuh"
#include "read.cuh"
#include "low.h"
#define GGML_COMMON_IMPL_CUDA
#define GGML_COMMON_DECL_CUDA
#include "../mmq/ggml-common.h"

template <int N> struct gl_int { static constexpr int value = N; };
template <typename F> static __device__ __forceinline__ void gl_low_as(int type, F f) {
    switch (type) {
        case GL_1S: f(gl_int<GL_1S>()); break;     case GL_2XXS: f(gl_int<GL_2XXS>()); break; case GL_2XS: f(gl_int<GL_2XS>()); break;
        case GL_2S: f(gl_int<GL_2S>()); break;     case GL_3XXS: f(gl_int<GL_3XXS>()); break; case GL_3S: f(gl_int<GL_3S>()); break;
        case GL_4XS: f(gl_int<GL_4XS>()); break;   case GL_Q4K: f(gl_int<GL_Q4K>()); break;   case GL_Q5K: f(gl_int<GL_Q5K>()); break;
    }
}
// The tables of the types with groups, made once on the card: a block copies the one it needs into shared memory.
GL_HD constexpr int gl_low_slot(int t) { return t == GL_2XXS ? 0 : t == GL_2XS ? 1 : t == GL_3XXS ? 2 : t == GL_1S ? 3 : t == GL_3S ? 4 : t == GL_2S ? 5 : -1; }
static __device__ uint4 gl_low_tab[6][GL_LUTL/16];
template <int TY> static __device__ __forceinline__ void gl_low_table(const void *grid) {
    for (int i = threadIdx.x; i < GL_LUTN; i += blockDim.x) ((uint32_t *)gl_low_tab[gl_low_slot(TY)])[i] = gl_low_entry<TY>(i, (const uint32_t *)grid);
}
static __global__ void gl_low_tables() {
    gl_low_table<GL_2XXS>(iq2xxs_grid); gl_low_table<GL_2XS>(iq2xs_grid); gl_low_table<GL_2S>(iq2s_grid);
    gl_low_table<GL_3XXS>(iq3xxs_grid); gl_low_table<GL_3S>(iq3s_grid);   gl_low_table<GL_1S>(iq1s_grid_gpu);
}
static __device__ __forceinline__ void gl_low_fill(uint32_t *lut, int type, int id, int nt) {
    const int k = gl_low_slot(type);
    if (k >= 0) for (int i = id; i < GL_LUTL/16; i += nt) ((uint4 *)lut)[i] = gl_low_tab[k][i];
}

// Blocks of the file -> records.  Block: 16 rows, 8 warps of units.
template <int TY> static __global__ void gl_low_pack(const uint8_t *__restrict__ x, uint8_t *__restrict__ rec, int nunits) {
    typedef gl_lt<TY> T;
    const int tile = blockIdx.x, lane = threadIdx.x & 31, g = lane*8/T::POS, p = lane % (T::POS/8);
    if (lane >= T::POS) return;
    for (int u = threadIdx.x >> 5; u < nunits; u += blockDim.x >> 5) {
        const uint8_t *const b = x + ((int64_t)(tile*16 + g)*nunits + u)*gl_low_bytes(TY);
        gl_low_pack_pos<TY>(b, b + (int64_t)8*nunits*gl_low_bytes(TY), rec + ((int64_t)tile*nunits + u)*T::REC, g, p);
    }
}

// Products over 16 of the 32 values, for the types with a scale for 16: from zero, and as gl_mma_i8_base.
#ifndef GL_AMD
static __device__ __forceinline__ void gl_mma16(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b, int base) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a0), "r"(a1), "r"(b), "r"(base));
}
#else                       // Radeon: rocm/glimmer
static __device__ __forceinline__ void gl_mma16(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b, int base) { c[0] = c[1] = c[2] = c[3] = base; gla_tensor_i8(c, a0, a1, 0, 0, b, 0); }
#endif
// What the tensor cores take of sub-block s of a record: rows g and g + 8, values 4t.. and 16 + 4t.. (the order of gl_mma_i8).
template <int TY> static __device__ __forceinline__ uint4 gl_low_frag(const gl_low_reg<TY> &x, int s, int t, const uint32_t *lut) {
    return make_uint4(gl_low_val<TY>(x, 0, s, 0, t, lut), gl_low_val<TY>(x, 1, s, 0, t, lut), gl_low_val<TY>(x, 0, s, 1, t, lut), gl_low_val<TY>(x, 1, s, 1, t, lut));
}
static __device__ __forceinline__ float2 gl_low_d(uint32_t d) { return __half22float2(*(const half2 *)&d); }

// ---- a few rows of activations ------------------------------------------------------------------
struct gl_low_seg { const char *w; float *dst; int npairs, type; };         // pairs of tiles: 32 rows
// parts: the units in that many shares, whose sums the next kernel adds, dst[part][col][row] (gl_resid).  split: warps that
// share the units of a pair of tiles, 1 .. 8, their sums are added in the block.  cmax: maxima of the chunks of 64 rows.
struct gl_low_args { gl_low_seg s[4]; int nseg; const int4 *y; int nunits, parts, split; float *cmax; gl_mats out; };
template <bool GLU, int NC = GL_TCG> struct gl_low_mem { uint32_t lut[GLU ? 2 : 1][GL_LUTN]; float up[GLU ? 8*2*(NC > GL_TCG ? NC : GL_TCG)*4*32 : 4]; };

// sum += 32 rows x nu units.  row: bytes from a tile to the next one.
template <int TY, int NC>
static __device__ __forceinline__ void gl_low_run(float (&sum)[2][NC][4], const uint8_t *w, int64_t row, const int4 *y, int nu, const uint32_t *lut, int lane) {
    typedef gl_lt<TY> T;
    const int t = lane & 3;
    gl_low_reg<TY> x[2]; gl_low_head<TY> next[2];
    gl_yreg<NC> v;
    gl_low_get<TY>(x[0], w, lane); gl_low_get<TY>(x[1], w + row, lane);
    v.load(y, lane);
#pragma unroll 1
    for (int u = 0; u < nu; ++u) {
        // What a sub-block no longer needs takes the next unit: the wait is hidden behind the others.  The last unit reads itself.
        if (u + 1 < nu) w += T::REC;
        gl_low_header<TY>(next[0], w, lane); gl_low_header<TY>(next[1], w + row, lane);
        v.next = y + min(u + 1, nu - 1)*(GL_CG*GL_Y_INT4);
        float d[2][2], n[2][2];                                 // [tile][row]
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int i = 0; i < 2; ++i) { const float2 h = gl_low_d(x[m].o.d[i]); d[m][i] = h.x*(T::UNIT/GL_DUP); n[m][i] = h.y*(1.0f/GL_DUP); }
        const auto sub = [&](auto is) {
            constexpr int s = decltype(is)::value;
            int2 q[NC]; float2 dy[NC], db[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const uint4 sq = v.s[c][s >> 2];
                const uint32_t sw = (s & 2) ? ((s & 1) ? sq.w : sq.z) : ((s & 1) ? sq.y : sq.x);
                q[c] = v.val(c, s); dy[c] = gl_low_d(sw);
                db[c] = make_float2(-dy[c].x*GL_MBASEF, -dy[c].y*GL_MBASEF);
            }
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const uint4 a = gl_low_frag<TY>(x[m], s, t, lut);
                float f[2][2];                                  // [row][half, or value and min]
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    f[i][0] = d[m][i]*(float)gl_low_scale<TY>(x[m].o, i, s, 0);
                    f[i][1] = T::HALF ? d[m][i]*(float)gl_low_scale<TY>(x[m].o, i, s, 1) : T::MINS ? -n[m][i]*(float)gl_low_min<TY>(x[m].o, i, s) : 0.0f;
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int C[4], E[4];
                    if constexpr (T::HALF) { gl_mma16(C, a.x, a.y, q[c].x, GL_MBASE); gl_mma16(E, a.z, a.w, q[c].y, GL_MBASE); }
                    else gl_mma_i8_base(C, a.x, a.y, a.z, a.w, q[c].x, q[c].y);
                    if constexpr (T::MINS) gl_mma_i8_base(E, 0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u, q[c].x, q[c].y);
#pragma unroll
                    for (int l = 0; l < 4; ++l) {               // the products are exact; rounded with the scale of the column, then in the sum
                        const float y0 = l & 1 ? dy[c].y : dy[c].x, b0 = l & 1 ? db[c].y : db[c].x;
                        sum[m][c][l] = fmaf(f[l >> 1][0], fmaf(y0, __int_as_float(C[l]), b0), sum[m][c][l]);
                        if constexpr (T::HALF || T::MINS) sum[m][c][l] = fmaf(f[l >> 1][1], fmaf(y0, __int_as_float(E[l]), b0), sum[m][c][l]);
                    }
                }
            }
            gl_low_refill<TY, s>(x[0], w, lane); gl_low_refill<TY, s>(x[1], w + row, lane);
            v.used(s, lane);
        };
        sub(gl_int<0>()); sub(gl_int<1>()); sub(gl_int<2>()); sub(gl_int<3>()); sub(gl_int<4>()); sub(gl_int<5>()); sub(gl_int<6>()); sub(gl_int<7>());
        x[0].o = next[0]; x[1].o = next[1];
    }
}
// GLU: s[0] is up and s[1] the gate, silu(gate)*up is quantised for the down matrix (gl_glu_out); split is 2 or more.
// The table takes most of the shared memory and the weights most of the registers: a block on a processor.
template <int NC, bool GLU>
static __global__ void __launch_bounds__(256, 1) gl_low_few(const gl_low_args a) {
    extern __shared__ __align__(16) char smem[];
    gl_low_mem<GLU, NC> &M = *(gl_low_mem<GLU, NC> *)smem;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int nslots = 8/a.split, slot = warp % nslots, share = warp/nslots;
    int pair = blockIdx.x*nslots, sg = 0, part = 0;             // pairs of the block: of one matrix, they come by 8
    if (a.parts > 1) { pair += slot; part = pair/a.s[0].npairs; pair %= a.s[0].npairs; }
    else { if (!GLU) while (sg < a.nseg - 1 && pair >= a.s[sg].npairs) pair -= a.s[sg++].npairs; pair += slot; }
    const bool on = pair < a.s[sg].npairs && part < a.parts;
    const int nu = a.nunits/a.parts, u0 = part*nu + share*nu/a.split, u1 = part*nu + (share + 1)*nu/a.split;
    float acc[GLU ? 2 : 1][2][NC][4] = {};
#pragma unroll
    for (int m = 0; m < (GLU ? 2 : 1); ++m) gl_low_fill(M.lut[m], a.s[sg + m].type, threadIdx.x, 256);
    __syncthreads();
    if (on && u0 < u1)
#pragma unroll
        for (int m = 0; m < (GLU ? 2 : 1); ++m) {
            const gl_low_seg &s = a.s[sg + m];
            gl_low_as(s.type, [&](auto ty) {
                constexpr int TY = decltype(ty)::value;
                const int64_t row = (int64_t)a.nunits*gl_lt<TY>::REC;
                gl_low_run<TY, NC>(acc[m], (const uint8_t *)s.w + 2*pair*row + (int64_t)u0*gl_lt<TY>::REC, row, a.y + u0*(GL_CG*GL_Y_INT4), u1 - u0, M.lut[m], lane);
            });
            if (GLU && m == 0)                                  // up waits in memory: the gate takes the registers
#pragma unroll
                for (int i = 0; i < 2*NC*4; ++i) M.up[(warp*2*NC*4 + i)*32 + lane] = acc[0][i/(NC*4)][i/4 % NC][i & 3];
        }
    if (GLU && on && u0 < u1)
#pragma unroll
        for (int i = 0; i < 2*NC*4; ++i) acc[0][i/(NC*4)][i/4 % NC][i & 3] = M.up[(warp*2*NC*4 + i)*32 + lane];
    // The shares -> the first one, in a fixed order; the tables are no longer read.
    constexpr int N = 2*NC*4;
    float *const buf = (float *)smem;
    static_assert(2*4*N*32*4 <= (int)sizeof(M.lut[0]), "sums");
#pragma unroll
    for (int m = 0; m < (GLU ? 2 : 1); ++m) {
        float *const v = &acc[m][0][0][0];
        for (int o = a.split >> 1; o; o >>= 1) {
            __syncthreads();
            if (share >= o && share < 2*o)
#pragma unroll
                for (int i = 0; i < N; ++i) buf[(((share - o)*nslots + slot)*N + i)*32 + lane] = v[i];
            __syncthreads();
            if (share < o)
#pragma unroll
                for (int i = 0; i < N; ++i) v[i] += buf[((share*nslots + slot)*N + i)*32 + lane];
        }
    }
    __syncthreads();
    if constexpr (GLU) {                                        // 16 rows a warp, those of a pair to two warps
        float two[2][NC][4];
        if (share == 0)
#pragma unroll
            for (int i = 0; i < 2*N; ++i) buf[(slot*2*N + i)*32 + lane] = acc[i/N][i/(NC*4) & 1][i/4 % NC][i & 3];
        __syncthreads();
        if (warp < 2*nslots)
#pragma unroll
            for (int i = 0; i < N; ++i) two[i/(NC*4)][i/4 % NC][i & 3] = buf[((warp >> 1)*2*N + (i/(NC*4)*2 + (warp & 1))*NC*4 + i % (NC*4))*32 + lane];
        __syncthreads();
        if (warp < 2*nslots) gl_glu_out<NC>(a.out, two, smem, nslots);
        else { __syncthreads(); __syncthreads(); __syncthreads(); }         // those of gl_glu_out
    } else {
        if (share) return;
        const int64_t nrows = (int64_t)a.s[sg].npairs*32;
        if (on)
#pragma unroll
            for (int c = 0; c < NC; ++c)
#pragma unroll
                for (int l = 0; l < 4; ++l)
#pragma unroll
                    for (int m = 0; m < 2; ++m) a.s[sg].dst[((int64_t)part*GL_ROWS + c*8 + 2*t + (l & 1))*nrows + pair*32 + 16*m + g + 8*(l >> 1)] = acc[0][m][c][l];
        if (!a.cmax) return;                                    // else split is 1, and two warps have a chunk
        if (on)
#pragma unroll
            for (int c = 0; c < NC; ++c)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float m = fmaxf(fmaxf(acc[0][0][c][i], acc[0][0][c][i + 2]), fmaxf(acc[0][1][c][i], acc[0][1][c][i + 2]));
#pragma unroll
                    for (int o = 16; o >= 4; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
                    if (g == 0) buf[warp*32 + c*8 + 2*t + i] = m;
                }
        __syncthreads();
        if (on && (warp & 1) == 0 && lane < NC*8) a.cmax[(int64_t)lane*(nrows/64) + pair/2] = fmaxf(buf[warp*32 + lane], buf[(warp + 1)*32 + lane]);
    }
}

// ---- wide batches ---------------------------------------------------------------------------------
#define GL_LCOLS 192            // columns of a block, 64 at a time; 6 blocks in a batch of GL_MAXB_LOW
struct gl_low_rargs { gl_low_seg s[4]; int nseg; gl_ywide y; int ncols; };
template <bool GLU> struct gl_low_rmem {
    uint32_t lut[GLU ? 2 : 1][GL_LUTN];
    struct { int2 q[8][8][32]; float4 s[8][4]; } st[2];         // activations: 64 columns of a unit, and the next ones
};
// A unit of 16 rows as the tensor cores take it: decoded once for all the columns of the block.
struct gl_low_store { uint4 a[8]; uint32_t o[sizeof(gl_low_head<GL_Q5K>)/4]; };
template <int TY> static __device__ __forceinline__ void gl_low_first(gl_low_store &store, const uint8_t *rec, const uint32_t *lut, int lane) {
    static_assert(sizeof(gl_low_head<TY>) <= sizeof(store.o), "header of a record");
    gl_low_reg<TY> n;
    gl_low_get<TY>(n, rec, lane);
#pragma unroll
    for (int s = 0; s < 8; ++s) store.a[s] = gl_low_frag<TY>(n, s, lane & 3, lut);
    *(gl_low_head<TY> *)store.o = n.o;
}
// f += 16 rows x a unit x 64 columns.  The scales are integers up to 63 and an activation unit has one: a unit is added in
// integers, below 2^31, and rounded once.  LAST: the last columns of the unit, the record `next` takes its place.
template <int TY, bool LAST>
static __device__ __forceinline__ void gl_low_unit(float (*f)[4], gl_low_store &store, const uint8_t *next, const int2 (*q)[8][32], const float4 (*y)[4], const uint32_t *lut, int lane) {
    typedef gl_lt<TY> T;
    gl_low_head<TY> &o = *(gl_low_head<TY> *)store.o;
    gl_low_reg<TY> n;
    if (LAST) gl_low_get<TY>(n, next, lane);
    const int t = lane & 3;
    int C[8][4], N[8][4];
    const auto sub = [&](auto is) {
        constexpr int s = decltype(is)::value;
        const uint4 a = store.a[s];
        int k[2][2];
#pragma unroll
        for (int i = 0; i < 2; ++i) { k[i][0] = gl_low_scale<TY>(o, i, s, 0); k[i][1] = T::HALF ? gl_low_scale<TY>(o, i, s, 1) : T::MINS ? gl_low_min<TY>(o, i, s) : 0; }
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
        if (LAST) store.a[s] = gl_low_frag<TY>(n, s, t, lut);
    };
    sub(gl_int<0>()); sub(gl_int<1>()); sub(gl_int<2>()); sub(gl_int<3>()); sub(gl_int<4>()); sub(gl_int<5>()); sub(gl_int<6>()); sub(gl_int<7>());
    const float2 h0 = gl_low_d(o.d[0]), h1 = gl_low_d(o.d[1]);
    if (LAST) o = n.o;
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
}
static __device__ __forceinline__ void gl_low_meet() {
#if defined(__CUDA_ON_CPU__) || defined(GL_AMD)
    __syncthreads();
#else
    asm volatile("barrier.sync 0;" ::: "memory");
#endif
}
// A block computes 128 rows x 192 columns, a warp 16 rows; GLU: 64 rows of up (s[0]), 4 warps, and of the gate (s[1]).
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
    const int type = a.s[sg].type;
    const uint32_t *const lut = M.lut[GLU ? sg : 0];
    const uint8_t *const w = (const uint8_t *)a.s[sg].w + (int64_t)tile*nunits*16*gl_low_bytes(type);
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
    // The type is chosen once, out of the loop: chosen inside, the compiler kept 750 loads of registers in local memory.  The warps
    // of a GLU can then wait at the barriers of two loops: gl_low_meet, not __syncthreads, which wants one and the same instruction.
    gl_low_as(type, [&](auto ty) {
        constexpr int TY = decltype(ty)::value;
        gl_low_meet();
        gl_low_first<TY>(x, w, lut, lane);
#pragma unroll 1
        for (int u = 0; u < nunits; ++u) {
            const uint8_t *const next = w + (int64_t)min(u + 1, nunits - 1)*16*gl_low_bytes(TY);
#pragma unroll
            for (int i = 0; i < NQ; ++i) {
                const int k = u*NQ + i;
                gl_cp_wait<0>();
                gl_low_meet();                                  // step k is there, step k - 1 is no longer read
                if (k + 1 < steps) load(k + 1);
                if (cb0 + i*8 < all) {
                    if (i == NQ - 1) gl_low_unit<TY, true>(f + i*8, x, next, M.st[k & 1].q, M.st[k & 1].s, lut, lane);
                    else gl_low_unit<TY, false>(f + i*8, x, nullptr, M.st[k & 1].q, M.st[k & 1].s, lut, lane);
                } else if (i == NQ - 1) gl_low_first<TY>(x, next, lut, lane);
            }
        }
    });
    float *const z = (float *)smem;                             // the gate, [warp][group of columns][value][lane]
    if constexpr (GLU) {
        static_assert(4*NB*4*32*4 <= sizeof(M.lut), "gate");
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

// Embedding rows in Q2_K, over the bus from the memory of the host: 2.2 KB a token.  A warp takes a block of 256 values.
static __global__ void gl_embed_q2k(const uint8_t *w, const int *tok, float *x, bool norm) {
    const int l = threadIdx.x & 31;
    const uint32_t *const b = (const uint32_t *)(w + ((int64_t)tok[blockIdx.x]*(GL_EMBD/256) + (threadIdx.x >> 5))*84);
    const uint32_t sc = b[l >> 3] >> (8*((l >> 1) & 3));       // 16 scales, 64 bytes of values, d, dmin; a scale for 16 values
    const float2 dm = __half22float2(*(const half2 *)(b + 20));
    const float s = dm.x*(float)(sc & 15), m = dm.y*(float)((sc >> 4) & 15);
    float v[8];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const uint32_t q = b[4 + 8*(l >> 4) + 2*(l & 3) + e] >> (2*((l >> 2) & 3));
#pragma unroll
        for (int i = 0; i < 4; ++i) v[4*e + i] = s*(float)((q >> (8*i)) & 3) - m;
    }
    gl_embed_out(v, x, blockIdx.x, norm);
}
