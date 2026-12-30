// Low-bit weights of Muse Glimmer, IQ1_S .. IQ4_XS, Q4_K and Q5_K: the packed records and their decoding.
// Also compiled without CUDA, by tests/test_glimmer_low.cpp.
//
// A record holds 16 rows x 256 columns in exactly 16 times the bytes of the GGUF block; only bits move, and they lie as the
// lanes of a tensor-core product read them.  Lane 4*g + t multiplies, of the rows g and g + 8 and of each sub-block of 32
// values, the values 4t.. and 16 + 4t.. : the halves h = t & 1 of the groups of 8 values t/2 and 2 + t/2.
//   words   IQ1_S .. IQ3_S: 32 numbers of BITS bits, number 16*(row g + 8) + 2*sub-block + (values 16..), for each g and pair of
//           lanes; IQ3_S for each lane, with groups of 4 values.  Q4_K, Q5_K, IQ4_XS: 16 words of 4-bit values for each lane.
//   header  [row] half d, then [row] 4-bit scales of the 8 sub-blocks, two sets where a scale is for 16 values;
//           Q4_K, Q5_K, IQ4_XS: [row] the first bytes of the block, as they are.
// A number holds a group and its signs in an order that lets each half find its 4 signed values in a table of 4096 entries.
// Where 7 signs are stored, the eighth makes the number of ones even: the parity of the first four, p, is that of the last
// four, so p and three signs give the fourth.
//   IQ2_XXS  signs 0-2, group 8 bits, p, signs 4-6              half 0: bits 0-11   half 1: bits 3-14
//   IQ2_XS   signs 0-2, group 9 bits, signs 4-6, p              half 0: bits 0-11   half 1: bits 3-14, then p on the last value
//   IQ2_S    signs 0-1, group 10 bits, signs 4-5, 2-3, 6-7      half 0: bits 0-11   half 1: bits 2-13, then two signs
//   IQ3_XXS  signs 0-2, group 8 bits, p, group 8 bits, signs 4-6   half 0: bits 0-11   half 1: bits 11-22
//   IQ1_S    group 11 bits, to which the shift of the sub-block (bit 3 of its scale) is added
//   IQ3_S    group 9 bits, signs 0-3 (one table)
//
// The tables and block formats come from the MIT-licensed ggml.  Copyright (c) 2023-2026 The ggml authors, see licenses/.
#pragma once
#include <cstdint>
#include <cstring>
#if defined(__CUDACC__) || defined(GL_AMD)
#define GL_HD static __host__ __device__ __forceinline__
#else
#define GL_HD static inline
#endif

enum { GL_Q4K = 12, GL_Q5K = 13, GL_2XXS = 16, GL_2XS = 17, GL_3XXS = 18, GL_1S = 19, GL_3S = 21, GL_2S = 22, GL_4XS = 23 };

// Bytes of 256 values, 0: no record.
GL_HD constexpr int gl_low_bytes(int t) {
    return t == GL_Q4K ? 144 : t == GL_Q5K ? 176 : t == GL_2XXS ? 66 : t == GL_2XS ? 74 : t == GL_3XXS ? 98 : t == GL_1S ? 50 : t == GL_3S ? 110 : t == GL_2S ? 82 : t == GL_4XS ? 136 : 0;
}
template <int TY> struct gl_lt {
    static constexpr bool MINS = TY == GL_Q4K || TY == GL_Q5K;          // value = d*scale*q - dmin*min
    static constexpr bool HALF = TY == GL_2XS || TY == GL_2S;           // a scale for 16 values, else for 32
    static constexpr int  BITS = TY == GL_1S ? 11 : TY == GL_3S ? 13 : TY == GL_2XXS ? 15 : TY == GL_2XS ? 16 : TY == GL_2S ? 18 : TY == GL_3XXS ? 23 : 0;
    static constexpr int  STEP = TY == GL_3XXS ? 11 : TY == GL_2S ? 2 : TY == GL_2XXS || TY == GL_2XS ? 3 : 0;      // from the bits of half 0 to those of half 1
    static constexpr int  AT0  = TY == GL_2XS ? 2 : 0;                  // bit of the first number, the last one ends in word 0
    static constexpr int  W = BITS ? BITS : TY == GL_Q5K ? 20 : 16, POS = BITS && TY != GL_3S ? 16 : 32;            // words of a reader, readers
    static constexpr int  D = 4*W*POS, HW = MINS ? 4 : TY == GL_4XS || HALF ? 2 : 1;                                // header; its words for a row, but d
    static constexpr int  REC = 16*gl_low_bytes(TY);
    static constexpr float UNIT = TY == GL_3XXS ? 0.25f : TY == GL_3S || TY == GL_4XS || MINS ? 1.0f : 0.125f;     // of the decoded values
    static_assert(D + 16*4*HW + (BITS ? 32 : 0) == REC, "a record has the bytes of its blocks");
};
#define GL_LUTL 32768               // bytes of the table of a type
#define GL_LUTN (GL_LUTL/4)

GL_HD uint32_t gl_u16(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8; }
GL_HD uint32_t gl_u32(const uint8_t *p) { return gl_u16(p) | gl_u16(p + 2) << 16; }
GL_HD uint32_t gl_par4(uint32_t s) { return (0x6996u >> (s & 15u)) & 1u; }     // parity of 4 bits

// Group and signs of a number of the record.  b: the block, s: the sub-block, k: the group of 8 values (IQ3_S: of 4).
template <int TY> GL_HD uint32_t gl_low_number(const uint8_t *b, int s, int k) {
    const uint8_t *const q = b + 2;
    if (TY == GL_1S) return q[4*s + k] | ((gl_u16(q + 32 + 2*s) >> 3*k) & 7) << 8;
    if (TY == GL_3S) return q[8*s + k] | (uint32_t)((q[64 + s] >> k) & 1) << 8 | ((uint32_t)(q[72 + 4*s + (k >> 1)] >> 4*(k & 1)) & 15) << 9;
    if (TY == GL_2S) {
        const uint32_t i = q[4*s + k] | (uint32_t)((q[64 + s] >> 2*k) & 3) << 8, g = q[32 + 4*s + k];
        return (g & 3) | i << 2 | ((g >> 4) & 3) << 12 | ((g >> 2) & 3) << 14 | (g >> 6) << 16;
    }
    const uint32_t v = TY == GL_2XS ? gl_u16(q + 8*s + 2*k) : 0;
    const uint32_t g = TY == GL_2XS ? v >> 9 : (gl_u32(q + (TY == GL_3XXS ? 64 + 4*s : 8*s + 4)) >> 7*k) & 127, p = gl_par4(g), e = (g >> 4) & 7;
    if (TY == GL_2XS) return (g & 7) | (v & 511) << 3 | e << 12 | p << 15;
    if (TY == GL_2XXS) return (g & 7) | (uint32_t)q[8*s + k] << 3 | p << 11 | e << 12;
    return (g & 7) | (uint32_t)q[8*s + 2*k] << 3 | p << 11 | (uint32_t)q[8*s + 2*k + 1] << 12 | e << 20;
}
// Blocks of the rows g and g + 8 -> the words of reader p of row g (a lane, or a pair of lanes) and, by the first two, the headers.
template <int TY> GL_HD void gl_low_pack_pos(const uint8_t *b0, const uint8_t *b1, uint8_t *rec, int g, int p) {
    typedef gl_lt<TY> T;
    uint32_t w[24] = {};
    for (int r = 0; r < 2; ++r) {
        const uint8_t *const b = r ? b1 : b0;
        for (int s = 0; s < 8; ++s) for (int h = 0; h < 2; ++h) {
            if constexpr (T::BITS != 0) {
                const int at = (T::AT0 + T::BITS*(16*r + 2*s + h)) % (32*T::W);
                const uint32_t v = gl_low_number<TY>(b, s, (TY == GL_3S ? 4 : 2)*h + p);
                w[at >> 5] |= v << (at & 31);
                if ((at & 31) + T::BITS > 32) w[((at >> 5) + 1) % T::W] |= v >> (32 - (at & 31));
            } else { for (int i = 0; i < 4; ++i) {               // value j of the sub-block
                const int j = 16*h + 4*p + i;
                const uint32_t v = T::MINS ? (uint32_t)b[(TY == GL_Q5K ? 48 : 16) + 32*(s >> 1) + j] >> 4*(s & 1) : (uint32_t)b[8 + 16*s + (j & 15)] >> (j & 16 ? 4 : 0);
                w[4*(s >> 1) + 2*r + h] |= (v & 15) << (8*i + 4*(s & 1));
                if (TY == GL_Q5K) w[16 + (s >> 1)] |= (uint32_t)((b[16 + j] >> s) & 1) << (16*(s & 1) + 8*r + 4*h + i);
            } }
        }
    }
    const int pos = g*(T::POS/8) + p;
    int j = 0;                                                  // by 4, then by 2, then alone, as gl_low_words loads them
    for (; j + 4 <= T::W; j += 4) for (int i = 0; i < 4; ++i) ((uint32_t *)rec)[j*T::POS + 4*pos + i] = w[j + i];
    if (T::W & 2) { for (int i = 0; i < 2; ++i) ((uint32_t *)rec)[j*T::POS + 2*pos + i] = w[j + i]; j += 2; }
    if (T::W & 1) ((uint32_t *)rec)[j*T::POS + pos] = w[j];
    if (p > 1) return;
    const uint8_t *const b = p ? b1 : b0;
    const int r = g + 8*p;
    uint32_t *const o = (uint32_t *)(rec + T::D + (T::BITS ? 32 : 0));
    if (!T::BITS) for (int i = 0; i < T::HW; ++i) o[T::HW*r + i] = gl_u32(b + 4*i);
    else ((uint16_t *)(rec + T::D))[r] = (uint16_t)gl_u16(b);
    for (int e = 0; T::BITS && e < T::HW; ++e) {
        uint32_t x = 0;
        for (int s = 0; s < 8; ++s) {
            const uint8_t *const q = b + 2;
            const uint32_t v = TY == GL_3S ? q[104 + (s >> 1)] >> 4*(s & 1) : TY == GL_1S ? q[33 + 2*s] >> 4 : TY == GL_2XXS ? q[8*s + 7] >> 4 :
                               TY == GL_3XXS ? q[64 + 4*s + 3] >> 4 : q[(TY == GL_2XS ? 64 : 72) + s] >> 4*e;
            x |= (v & 15) << 4*s;
        }
        o[16*e + r] = x;
    }
}

// ---- tables ------------------------------------------------------------------------------------
GL_HD uint32_t gl_neg4(uint32_t v, uint32_t s) {                   // bytes v > 0, negated where a bit of s is set
    const uint32_t o = ((s & 15u)*0x00204081u) & 0x01010101u;
    return (v ^ o*0xFFu) + o;
}
GL_HD uint32_t gl_addb(uint32_t a, uint32_t b) { return ((a & 0x7F7F7F7Fu) + (b & 0x7F7F7F7Fu)) ^ ((a ^ b) & 0x80808080u); }
// Entry i of the table of a type, the 4 values of a half; entries 4096.. are those of half 1.  grid: the groups, as in ggml.
template <int TY> GL_HD uint32_t gl_low_entry(int i, const uint32_t *grid) {
    const uint32_t h = (uint32_t)i >> 12, x = (uint32_t)i & 4095u;
    if (TY == GL_3S) return gl_neg4(grid[i & 511], (uint32_t)i >> 9);
    if (TY == GL_1S) {
        const uint32_t u = grid[x & 2047], f = x & 2048 ? 0xF7F7F7F7u : 0xF9F9F9F9u;
        return h ? gl_addb((u >> 1) & 0x78787878u, f) : gl_addb((u & 0x0F0F0F0Fu) << 3, f);
    }
    if (TY == GL_2S) return gl_neg4(grid[2*(h ? x & 1023 : x >> 2) + h], h ? x >> 10 : x & 3);
    const uint32_t s = h ? x >> 9 : x & 7, p = TY == GL_2XS ? 0 : TY == GL_2XXS || !h ? (x >> (h ? 8 : 11)) & 1 : x & 1;
    const uint32_t k = TY == GL_2XS ? (h ? x & 511 : x >> 3) : TY == GL_3XXS && h ? (x >> 1) & 255 : (h ? x : x >> 3) & 255;
    return gl_neg4(TY == GL_3XXS ? grid[k] : grid[2*k + h], s | (p ^ gl_par4(s)) << 3);
}

// ---- decoding ----------------------------------------------------------------------------------
GL_HD uint32_t gl_fsh(uint32_t lo, uint32_t hi, uint32_t n) {      // 32 bits of hi:lo from bit n, n <= 32
#ifdef __CUDA_ARCH__
    return __funnelshift_rc(lo, hi, n);
#else
    return n >= 32 ? hi : (uint32_t)(((uint64_t)hi << 32 | lo) >> n);
#endif
}
GL_HD uint32_t gl_nl4(uint32_t x) {                                // 4 numbers of 4 bits, in bytes -> the values of IQ4_XS
    const auto pick = [](uint32_t a, uint32_t b, uint32_t s) {     // the bytes of b:a that the low 3 bits of the bytes of s name
#ifdef __CUDA_ARCH__
        return __byte_perm(a, b, s);
#else
        const uint64_t v = (uint64_t)b << 32 | a; uint32_t r = 0;
        for (int i = 0; i < 4; ++i) r |= (uint32_t)((v >> (8*((s >> 4*i) & 7))) & 0xFF) << 8*i;
        return r;
#endif
    };
#if defined(GL_AMD) && (defined(__CUDA_ARCH__) || defined(__CUDA_ON_CPU__))                      // Radeon: one instruction picks 4 of 8 bytes
    const uint32_t j = x & 0x07070707u, m = ((x >> 3) & 0x01010101u)*0xFFu;
    return (__builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, j) & ~m) | (__builtin_amdgcn_perm(0x71594535u, 0x26190D01u, j) & m);
#endif
    const uint32_t y = (x | x >> 4) & 0x00FF00FFu, n = (y | y >> 8) & 0xFFFFu, i = n & 0x7777u, hi = ((x >> 3) & 0x01010101u)*0xFFu;
    return (pick(0xBFAD9881u, 0xF6EADDCFu, i) & ~hi) | (pick(0x26190D01u, 0x71594535u, i) & hi);
}
// The record in the registers of a lane: chunks of 4 words, then the 2 and the 1 that are left; and the header.
template <int TY> struct gl_low_head { uint32_t d[2], h[2][gl_lt<TY>::HW]; };          // [row g, g + 8]; d: a half
template <int TY> struct gl_low_reg { uint32_t w[gl_lt<TY>::W]; gl_low_head<TY> o; };
template <int TY> GL_HD constexpr int gl_low_chunks() { return gl_lt<TY>::W/4 + (gl_lt<TY>::W >> 1 & 1) + (gl_lt<TY>::W & 1); }
template <int TY> GL_HD constexpr int gl_low_word(int c) { return c < gl_lt<TY>::W/4 ? 4*c : c == gl_lt<TY>::W/4 ? 4*(gl_lt<TY>::W/4) : gl_lt<TY>::W - 1; }     // the first of a chunk
template <int TY> GL_HD constexpr int gl_low_size(int c) { return c < gl_lt<TY>::W/4 ? 4 : c == gl_lt<TY>::W/4 && (gl_lt<TY>::W & 2) ? 2 : 1; }
// The last sub-block whose values need a chunk: after it, its registers can take the next record.
template <int TY> GL_HD constexpr int gl_low_last(int c) {
    typedef gl_lt<TY> T;
    if (!T::BITS) return c < 4 ? 2*c + 1 : 7;
    const int w0 = gl_low_word<TY>(c), w1 = w0 + gl_low_size<TY>(c);
    int last = 0;
    for (int n = 0; n < 32; ++n) for (int b = 0; b < T::BITS; ++b) {
        const int w = ((T::AT0 + T::BITS*n + b) >> 5) % T::W, s = (n & 15) >> 1;
        if (w >= w0 && w < w1 && s > last) last = s;
    }
    return last;
}
template <int TY, int C> GL_HD void gl_low_chunk(gl_low_reg<TY> &x, const uint8_t *rec, int lane) {
    typedef gl_lt<TY> T;
    constexpr int W0 = gl_low_word<TY>(C), N = gl_low_size<TY>(C);
    const int pos = T::POS == 32 ? lane : lane >> 1;
    const uint32_t *const p = (const uint32_t *)rec + W0*T::POS + N*pos;
#ifdef __CUDA_ARCH__
    if constexpr (N == 4) { const uint4 v = *(const uint4 *)p; x.w[W0] = v.x; x.w[W0 + 1] = v.y; x.w[W0 + 2] = v.z; x.w[W0 + 3] = v.w; }
    else if constexpr (N == 2) { const uint2 v = *(const uint2 *)p; x.w[W0] = v.x; x.w[W0 + 1] = v.y; }
    else x.w[W0] = *p;
#else
    for (int i = 0; i < N; ++i) x.w[W0 + i] = p[i];
#endif
}
// The chunks that sub-block S used last, from the record rec; S = -1: all of them.
template <int TY, int S, int C = 0> GL_HD void gl_low_refill(gl_low_reg<TY> &x, const uint8_t *rec, int lane) {
    if constexpr (C < gl_low_chunks<TY>()) {
        constexpr int LAST = gl_low_last<TY>(C);
        if constexpr (S < 0 || LAST == S) gl_low_chunk<TY, C>(x, rec, lane);
        gl_low_refill<TY, S, C + 1>(x, rec, lane);
    }
}
template <int TY> GL_HD void gl_low_header(gl_low_head<TY> &x, const uint8_t *rec, int lane) {
    typedef gl_lt<TY> T;
    const uint32_t *const o = (const uint32_t *)(rec + T::D + (T::BITS ? 32 : 0));
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int i = 0; i < 2; ++i) {
        const int r = (lane >> 2) + 8*i;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (int e = 0; e < T::HW; ++e) x.h[i][e] = o[T::BITS ? 16*e + r : T::HW*r + e];
        x.d[i] = T::BITS ? ((const uint16_t *)(rec + T::D))[r] : x.h[i][0];
    }
}
template <int TY> GL_HD void gl_low_get(gl_low_reg<TY> &x, const uint8_t *rec, int lane) { gl_low_refill<TY, -1>(x, rec, lane); gl_low_header<TY>(x.o, rec, lane); }
// Row i (g or g + 8), sub-block s: the 4 values 16*k + 4t.. as signed bytes.  lut: the table of the type; t: the lane & 3.
template <int TY> GL_HD uint32_t gl_low_val(const gl_low_reg<TY> &x, int i, int s, int k, int t, const uint32_t *lut) {
    typedef gl_lt<TY> T;
    if constexpr (T::BITS == 0) {
        uint32_t v = (x.w[4*(s >> 1) + 2*i + k] >> 4*(s & 1)) & 0x0F0F0F0Fu;
        if constexpr (TY == GL_4XS) v = gl_nl4(v);
        if constexpr (TY == GL_Q5K) v |= ((((x.w[16 + (s >> 1)] >> (16*(s & 1) + 8*i + 4*k)) & 15u)*0x00204081u) & 0x01010101u) << 4;
        return v;
    } else {
        // Numbers that lie in one word read no other: its registers may be waiting for the next record.
        const int n = 16*i + 2*s + k, at = T::AT0 + T::BITS*n - 2, j = at >> 5, r = at & 31, h = t & 1;
        uint32_t v;                                             // the entry times 4, in bits 2-13: an address
        if (at < 0) v = (x.w[0] << 2) >> T::STEP*h;
        else if (r + T::STEP + (TY == GL_3S ? 15 : 14) <= 32) v = x.w[j] >> (r + T::STEP*h);
        else if (r + T::STEP <= 32) v = gl_fsh(x.w[j], x.w[(j + 1) % T::W], (uint32_t)(r + T::STEP*h));
        else v = gl_fsh(x.w[j], x.w[(j + 1) % T::W], (uint32_t)r) >> T::STEP*h;
        const auto at4 = [&](const uint32_t *l, uint32_t o) { return *(const uint32_t *)((const char *)l + o); };
        if constexpr (TY == GL_3S) return at4(lut, v & 0x7FFC);
        const uint32_t *const l = lut + 4096*h;
        if constexpr (TY == GL_1S) return at4(l, (v & 0x1FFC) | (((x.o.h[i][0] >> (4*s + 3)) & 1u) << 13));
        v = at4(l, v & 0x3FFC);
        if constexpr (TY == GL_2XS) {                           // p: the sign of the last value turns
            const int b = 17 + 16*n;
            const uint32_t m = ((x.w[(b >> 5) % T::W] >> (b & 31)) & 1u)*0xFF000000u;
            v = (v ^ m) - m;
        }
        if constexpr (TY == GL_2S) {                            // the signs of the last two values
            const int b = 18*n + 14;
            const uint32_t e = (b & 31) + 4 <= 32 ? x.w[b >> 5] >> ((b & 31) + 2*h) : gl_fsh(x.w[b >> 5], x.w[((b >> 5) + 1) % T::W], (uint32_t)((b & 31) + 2*h));
            const uint32_t o = ((e & 3u)*0x00810000u) & 0x01010000u;
            v = (v ^ o*0xFFu) + o;
        }
        return v;
    }
}
// The scale of the values 16*k.. of sub-block s of row i.  Value = d*UNIT*scale*v; with mins, dmin*min less.
template <int TY> GL_HD int gl_low_scale(const gl_low_head<TY> &o, int i, int s, int k) {
    typedef gl_lt<TY> T;
    if constexpr (T::BITS != 0) {
        const uint32_t c = o.h[i][T::HALF ? k : 0], v = s ? c >> (4*s - 1) : c << 1;
        return (int)((v & (TY == GL_1S ? 0x0Eu : 0x1Eu)) | 1u);
    } else if constexpr (TY == GL_4XS) return (int)(((o.h[i][1] >> 4*s) & 15) | ((o.h[i][0] >> (16 + 2*s)) & 3) << 4) - 32;
    else {
        const int j = 8*(s & 3);
        return (int)(s < 4 ? (o.h[i][1] >> j) & 63 : ((o.h[i][3] >> j) & 15) | ((o.h[i][1] >> (j + 6)) & 3) << 4);
    }
}
template <int TY> GL_HD int gl_low_min(const gl_low_head<TY> &o, int i, int s) {
    if constexpr (gl_lt<TY>::MINS) {
        const int j = 8*(s & 3);
        return (int)(s < 4 ? (o.h[i][2] >> j) & 63 : ((o.h[i][3] >> (j + 4)) & 15) | ((o.h[i][2] >> (j + 6)) & 3) << 4);
    } else return 0;
}
