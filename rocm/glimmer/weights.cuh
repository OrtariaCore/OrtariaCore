// Weight records for a Radeon, in one of two orders.  Every format of the engine is here: the compact Q4_K of layout.cuh (GL_R4), and
// the types of low.h, of which GL_REC8 is Q4_K and GL_REC3 is IQ3_S to the byte.
//
// Order D, for dot4: the records of cuda/glimmer as they are.  Lane 4g+t has the rows g and g+8, and of each sub-block the words t and
// t+4 (a word: 4 values).
// Order W, for WMMA: lane l has the row l % 16, and of each sub-block the words 4i + 2h + k, h = l / 16, i and k = 0, 1.  i is the half
// of 16 values, which has its own scale in some types.  Same bytes, same headers: only the values move.
//   types whose reader is a pair of lanes: the 16 numbers 2*sub-block + i of BITS bits, in a row; W/2 words, then 16 bits if W is odd
//   the others: the words of low.h, as if (row g + 8i, word t + 4k) were (row l % 16, word 4i + 2h + k)
#pragma once
#include "../../cuda/glimmer/low.cuh"

enum { GL_R4 = 1 };                         // Q4_K with one scale and one min for a block (GL_REC)
template <int TY> struct gla_t : gl_lt<TY> {
    typedef gl_lt<TY> L;
    static constexpr bool ONE = false, PAIR = L::POS == 16;         // PAIR: a number has 8 values
    static constexpr int WW = PAIR ? (L::W + 1)/2 : L::W;           // words of a lane in order W
};
template <> struct gla_t<GL_R4> {
    static constexpr bool ONE = true, PAIR = false, MINS = true, HALF = false;
    static constexpr int BITS = 0, W = 16, WW = 16, POS = 32, REC = GL_REC;
    static constexpr float UNIT = 1.0f;
};
static inline __host__ __device__ int gla_bytes(int type) { return type == GL_R4 ? GL_REC : 16*gl_low_bytes(type); }
static inline __host__ __device__ bool gla_mins(int type) { return type == GL_Q4K || type == GL_Q5K; }     // needs the sums of the sub-blocks

// What a lane needs of the header of a row: value = a*(scale of the sub-block)*v - b*(min of the sub-block), or a*v - b.
template <int TY> struct gla_head {
    uint32_t d, h[TY == GL_R4 ? 1 : gl_lt<TY == GL_R4 ? GL_Q4K : TY>::HW];
    __device__ __forceinline__ void load(const uint8_t *rec, int r) {
        if constexpr (TY == GL_R4) { d = ((const uint32_t *)(rec + GL_REC_HDR))[r]; h[0] = ((const uint16_t *)(rec + GL_REC_HDR + 64))[r]; }
        else {
            typedef gl_lt<TY> T;
            const uint32_t *const o = (const uint32_t *)(rec + T::D + (T::BITS ? 32 : 0));
            if constexpr (T::HW == 4) { const uint4 v = ((const uint4 *)o)[r]; h[0] = v.x; h[1] = v.y; h[2] = v.z; h[3] = v.w; }
            else
#pragma unroll
                for (int e = 0; e < T::HW; ++e) h[e] = o[T::BITS ? 16*e + r : T::HW*r + e];
            d = T::BITS ? ((const uint16_t *)(rec + T::D))[r] : h[0];
        }
    }
    __device__ __forceinline__ float2 ab() const {
        const float2 v = __half22float2(*(const half2 *)&d);
        if constexpr (TY == GL_R4) return make_float2(v.x*(float)(h[0] & 0xFF), v.y*(float)(h[0] >> 8));
        else return make_float2(v.x*gl_lt<TY>::UNIT, v.y);
    }
    __device__ __forceinline__ int scale(int s, int k) const {
        if constexpr (TY == GL_R4) return 1;
        else { gl_low_head<TY> o; 
#pragma unroll
            for (int e = 0; e < gl_lt<TY>::HW; ++e) o.h[0][e] = h[e];
            return gl_low_scale<TY>(o, 0, s, k); }
    }
    __device__ __forceinline__ uint32_t min4(int w) const {         // mins of the sub-blocks 4w .. 4w+3, a byte each
        if constexpr (TY == GL_Q4K || TY == GL_Q5K) return w ? ((h[3] >> 4) & 0x0F0F0F0Fu) | ((h[2] >> 2) & 0x30303030u) : h[2] & 0x3F3F3F3Fu;
        else return 0;
    }
};

// ---- order D ------------------------------------------------------------------------------------
template <int TY> struct gla_dreg {
    gl_low_reg<TY == GL_R4 ? GL_Q4K : TY> x;
    gla_head<TY> h[2];
    __device__ __forceinline__ void load(const uint8_t *rec, int lane) {
        gl_low_refill<TY == GL_R4 ? GL_Q4K : TY, -1>(x, rec, lane);
#pragma unroll
        for (int i = 0; i < 2; ++i) h[i].load(rec, (lane >> 2) + 8*i);
        if constexpr (TY == GL_1S) { x.o.h[0][0] = h[0].h[0]; x.o.h[1][0] = h[1].h[0]; }    // its scales choose the values
    }
    // word t + 4k of row g + 8i, sub-block s
    __device__ __forceinline__ uint32_t word(int i, int s, int k, int t, const uint32_t *lut) const { return gl_low_val<TY == GL_R4 ? GL_Q4K : TY>(x, i, s, k, t, lut); }
};

// ---- order W ------------------------------------------------------------------------------------
// Block of a row -> the words of the lane of half h.
template <int TY> GL_HD void gla_wpack(const uint8_t *b, int h, uint32_t (&w)[24]) {
    typedef gla_t<TY> T;
    for (int i = 0; i < 24; ++i) w[i] = 0;
    for (int s = 0; s < 8; ++s) for (int i = 0; i < 2; ++i) {
        if constexpr (T::PAIR) {
            const int at = T::BITS*(2*s + i);
            const uint32_t v = gl_low_number<TY>(b, s, 2*i + h);
            w[at >> 5] |= v << (at & 31);
            if ((at & 31) + T::BITS > 32) w[(at >> 5) + 1] |= v >> (32 - (at & 31));
        } else for (int k = 0; k < 2; ++k) {
            const int word = 4*i + 2*h + k;
            if constexpr (TY == GL_3S) {
                const int at = 13*(16*i + 2*s + k);
                const uint32_t v = gl_low_number<TY>(b, s, word);
                w[at >> 5] |= v << (at & 31);
                if ((at & 31) + 13 > 32) w[(at >> 5) + 1] |= v >> (32 - (at & 31));
            } else for (int e = 0; e < 4; ++e) {
                const int j = 4*word + e;
                const uint32_t v = TY == GL_4XS ? (uint32_t)b[8 + 16*s + (j & 15)] >> (j & 16 ? 4 : 0) : (uint32_t)b[(TY == GL_Q5K ? 48 : 16) + 32*(s >> 1) + j] >> 4*(s & 1);
                w[4*(s >> 1) + 2*i + k] |= (v & 15) << (8*e + 4*(s & 1));
                if (TY == GL_Q5K) w[16 + (s >> 1)] |= (uint32_t)((b[16 + j] >> s) & 1) << (16*(s & 1) + 8*i + 4*k + e);
            }
        }
    }
}
template <int TY> static __device__ __forceinline__ void gla_wstore(uint8_t *rec, const uint32_t (&w)[24], int lane) {
    typedef gla_t<TY> T;
    constexpr int N = T::PAIR ? T::W/2 : T::W, C = N/4, R = N % 4;
    for (int c = 0; c < C; ++c) ((uint4 *)rec)[c*32 + lane] = make_uint4(w[4*c], w[4*c + 1], w[4*c + 2], w[4*c + 3]);
    for (int r = 0; r < R; ++r) ((uint32_t *)rec)[C*128 + R*lane + r] = w[4*C + r];
    if (T::PAIR && (T::W & 1)) ((uint16_t *)rec)[N*64 + lane] = (uint16_t)w[N];
}
template <int TY> static __device__ __forceinline__ void gla_wload(uint32_t (&w)[gla_t<TY>::WW], const uint8_t *rec, int lane) {
    typedef gla_t<TY> T;
    constexpr int N = T::PAIR ? T::W/2 : T::W, C = N/4, R = N % 4;
#pragma unroll
    for (int c = 0; c < C; ++c) { const uint4 v = ((const uint4 *)rec)[c*32 + lane]; w[4*c] = v.x; w[4*c + 1] = v.y; w[4*c + 2] = v.z; w[4*c + 3] = v.w; }
#pragma unroll
    for (int r = 0; r < R; ++r) w[4*C + r] = ((const uint32_t *)rec)[C*128 + R*lane + r];
    if constexpr (T::PAIR && (T::W & 1)) w[N] = ((const uint16_t *)rec)[N*64 + lane];
}
// The two words 4i + 2h + k of sub-block s, from the words of the lane of half h.
template <int TY> static __device__ __forceinline__ void gla_wval(uint32_t (&o)[2], const uint32_t (&w)[gla_t<TY>::WW], const gla_head<TY> &hd, int s, int i, const uint32_t *lut) {
    typedef gla_t<TY> T;
    if constexpr (T::PAIR) {
        const int at = T::BITS*(2*s + i), j = at >> 5, r = at & 31;
        const uint32_t v = r + T::BITS <= 32 ? w[j] >> r : __funnelshift_rc(w[j], w[r + T::BITS <= 32 ? j : j + 1], (uint32_t)r);     // more bits above
        if constexpr (TY == GL_1S) {
            const uint32_t e = (v & 2047u) | ((hd.h[0] >> (4*s + 3)) & 1u) << 11;
            o[0] = lut[e]; o[1] = lut[4096 + e];
        } else { o[0] = lut[v & 4095u]; o[1] = lut[4096 + ((v >> T::STEP) & 4095u)]; }
        if constexpr (TY == GL_2XS) {                               // p, bit 15: the sign of the last value turns
            const uint32_t m = ((v >> 15) & 1u)*0xFF000000u;
            o[0] = (o[0] ^ m) - m; o[1] = (o[1] ^ m) - m;
        }
        if constexpr (TY == GL_2S)                                  // the signs of the last two values
#pragma unroll
            for (int k = 0; k < 2; ++k) { const uint32_t n = (((v >> (14 + 2*k)) & 3u)*0x00810000u) & 0x01010000u; o[k] = (o[k] ^ n*0xFFu) + n; }
    } else {
        constexpr int Y = TY == GL_R4 ? GL_Q4K : TY;
        gl_low_reg<Y> x;
#pragma unroll
        for (int e = 0; e < T::WW; ++e) x.w[e] = w[e];
#pragma unroll
        for (int k = 0; k < 2; ++k) o[k] = gl_low_val<Y>(x, i, s, k, 0, lut);
    }
}
// The words of the lane; those of a sub-block in the order of gla_wval, then gla_both.
template <int TY> struct gla_wreg {
    uint32_t w[gla_t<TY>::WW];
    gla_head<TY> h;
    __device__ __forceinline__ void load(const uint8_t *rec, int lane) { gla_wload<TY>(w, rec, lane); h.load(rec, lane & 15); }
    __device__ __forceinline__ void words(uint32_t (&o)[2], int s, int i, const uint32_t *lut) const { gla_wval<TY>(o, w, h, s, i, lut); }
};
// What WMMA takes: the words of both halves of the wave on RDNA3, those of the lane on RDNA4.
static __device__ __forceinline__ void gla_both(uint32_t (&o)[2*GLA_HALVES], const uint32_t (&w)[2], int h) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        o[k] = w[k];
        if constexpr (GLA_HALVES == 2) { const uint32_t other = gla_shfl_xor(w[k], 16); o[k] = h ? other : w[k]; o[2*GLA_HALVES - 2 + k] = h ? w[k] : other; }
    }
}

// Blocks of the file -> records in order W.  Block: 16 rows, 8 waves of units.  The record of order D gives the headers.
template <int TY> static __global__ void gla_pack_w(const uint8_t *__restrict__ x, uint8_t *__restrict__ rec, int nunits) {
    typedef gl_lt<TY> T;
    const int tile = blockIdx.x, lane = threadIdx.x & 31, g = lane*8/T::POS, p = lane % (T::POS/8);
    const auto src = [&](int u, int r) { return x + ((int64_t)(tile*16 + r)*nunits + u)*gl_low_bytes(TY); };
    for (int u = threadIdx.x >> 5; u < nunits; u += blockDim.x >> 5)
        if (lane < T::POS) gl_low_pack_pos<TY>(src(u, g), src(u, g + 8), rec + ((int64_t)tile*nunits + u)*T::REC, g, p);
    __syncthreads();
    for (int u = threadIdx.x >> 5; u < nunits; u += blockDim.x >> 5) {
        uint32_t w[24];
        gla_wpack<TY>(src(u, lane & 15), lane >> 4, w);
        gla_wstore<TY>(rec + ((int64_t)tile*nunits + u)*T::REC, w, lane);
    }
}
// The same for GL_R4.
static __global__ void gla_pack_w4(const char *__restrict__ x, char *__restrict__ rec, int nunits, int *fail) {
    const int tile = blockIdx.x, lane = threadIdx.x & 31, r = lane & 15;
    for (int u = threadIdx.x >> 5; u < nunits; u += blockDim.x >> 5) {
        const uint8_t *const b = (const uint8_t *)x + ((int64_t)(tile*16 + r)*nunits + u)*144;
        char *const o = rec + ((int64_t)tile*nunits + u)*GL_REC;
        uint32_t w[24];
        gla_wpack<GL_Q4K>(b, lane >> 4, w);
        gla_wstore<GL_Q4K>((uint8_t *)o, w, lane);
        if (lane > 15) continue;
        const uint32_t *const h = (const uint32_t *)b;              // as gl_pack
        const uint32_t d = h[1] & 0x3F, m = h[2] & 0x3F;
        const uint32_t ed = (d | ((d >> 4) << 6))*0x01010101u, em = (m | ((m >> 4) << 6))*0x01010101u, el = ((d & 15) | ((m & 15) << 4))*0x01010101u;
        if (h[1] != ed || h[2] != em || h[3] != el) *fail = 1;
        ((uint32_t *)(o + GL_REC_HDR))[r] = h[0];
        ((uint16_t *)(o + GL_REC_HDR + 64))[r] = (uint16_t)(d | (m << 8));
    }
}
