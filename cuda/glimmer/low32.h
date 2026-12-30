// Low-bit weights of Muse Glimmer: the records of 32 rows and their decoding, for the kernels of low32.cuh.  low.h has those
// of 16 rows, and what the two share.
//
// A record holds 32 rows x 256 columns in exactly 32 times the bytes of the GGUF block; only bits move.  A field is an array
// [sub-block of 32 values][row], so that the 32 lanes of a warp read one of their row each, for any sub-block.
//   IQ2_XXS  u64 {4 groups of 8 values, 4 x 7 signs, scale}
//   IQ2_XS   u64 {4 x (group 9 bits, 7 signs)}                    u8 two scales
//   IQ2_S    u64 {4 groups, 4 x 8 signs}                          u8 high bits of the groups     u8 two scales
//   IQ3_XXS  u64 {8 groups of 4 values}                           u32 4 x 7 signs, scale
//   IQ3_S    u64 {8 groups}                                       u32 4 x 8 signs                u8 high bits     [row] u32 scales
//   IQ1_S    u32 {4 groups}                                       u16 high bits, scale, shift
//   IQ4_XS   16 bytes of 4-bit values in order                                                                    [row] u32, u16 scales
//   Q4_K     16 bytes, values 4t.. in the low halves of word t, 16+4t.. in the high ones           [row] 12 bytes of scales and mins
//   Q5_K     the same, and u32 of fifth bits, that of value 4t+i at bit 8i+t                       [row] 12 bytes of scales and mins
// then [row] half d, or for Q4_K and Q5_K two halves d, dmin.
//
// The tables and block formats come from the MIT-licensed ggml.  Copyright (c) 2023-2026 The ggml authors, see licenses/.
#pragma once
#include "low.h"

namespace gl32 {
template <int TY> struct gl_lt {
    static constexpr bool MINS = TY == GL_Q4K || TY == GL_Q5K;          // value = d*scale*q - dmin*min
    static constexpr bool HALF = TY == GL_2XS || TY == GL_2S;           // a scale for 16 values, else for 32
    static constexpr int  MAIN = TY == GL_1S ? 4 : MINS || TY == GL_4XS ? 16 : 8;
    static constexpr int  X = 256*MAIN, XW = TY == GL_3XXS || TY == GL_3S || TY == GL_Q5K ? 4 : TY == GL_1S ? 2 : HALF ? 1 : 0;
    static constexpr int  Y = X + 256*XW, YW = TY == GL_2S || TY == GL_3S ? 1 : 0;
    static constexpr int  H = Y + 256*YW, HW = MINS ? 12 : TY == GL_4XS ? 6 : TY == GL_3S ? 4 : 0;
    static constexpr int  D = H + 32*HW, REC = 32*gl_low_bytes(TY);
    static constexpr float UNIT = TY == GL_3XXS ? 0.25f : TY == GL_3S || TY == GL_4XS || MINS ? 1.0f : 0.125f;     // of the decoded values
    static_assert(D + (MINS ? 128 : 64) == REC, "a record has the bytes of its blocks");
};

// The block of row r -> the record.
template <int TY> GL_HD void gl_low_pack_row(const uint8_t *b, uint8_t *rec, int r) {
    typedef gl_lt<TY> T;
    const uint8_t *q = b + (T::MINS ? 16 : 2);
    for (int B = 0; B < 8; ++B) {
        uint32_t m[4] = {0, 0, 0, 0}, x = 0, y = 0;
        if (T::MINS) {
            const uint8_t *v = q + (TY == GL_Q5K ? 32 : 0) + 32*(B >> 1);
            for (int i = 0; i < 32; ++i) m[(i & 15) >> 2] |= (uint32_t)((v[i] >> (4*(B & 1))) & 15) << (8*(i & 3) + (i & 16 ? 4 : 0));
            if (TY == GL_Q5K) for (int i = 0; i < 32; ++i) x |= (uint32_t)((q[i] >> B) & 1) << (8*(i & 3) + (i >> 2));
        } else if (TY == GL_4XS) { for (int i = 0; i < 32; ++i) m[i >> 3] |= (uint32_t)((b[8 + 16*B + (i & 15)] >> (i & 16 ? 4 : 0)) & 15) << 4*(i & 7); }
        else if (TY == GL_2XXS) { m[0] = gl_u32(q + 8*B); m[1] = gl_u32(q + 8*B + 4); }
        else if (TY == GL_2XS)  { m[0] = gl_u32(q + 8*B); m[1] = gl_u32(q + 8*B + 4); x = q[64 + B]; }
        else if (TY == GL_2S)   { m[0] = gl_u32(q + 4*B); m[1] = gl_u32(q + 32 + 4*B); x = q[64 + B]; y = q[72 + B]; }
        else if (TY == GL_3XXS) { m[0] = gl_u32(q + 8*B); m[1] = gl_u32(q + 8*B + 4); x = gl_u32(q + 64 + 4*B); }
        else if (TY == GL_3S)   { m[0] = gl_u32(q + 8*B); m[1] = gl_u32(q + 8*B + 4); x = gl_u32(q + 72 + 4*B); y = q[64 + B]; }
        else                    { m[0] = gl_u32(q + 4*B); x = q[32 + 2*B] | (uint32_t)q[33 + 2*B] << 8; }
        const int at = 32*B + r;
        for (int i = 0; i < T::MAIN/4; ++i) ((uint32_t *)rec)[at*(T::MAIN/4) + i] = m[i];
        if (T::XW == 4) ((uint32_t *)(rec + T::X))[at] = x;
        else if (T::XW == 2) ((uint16_t *)(rec + T::X))[at] = (uint16_t)x;
        else if (T::XW == 1) rec[T::X + at] = (uint8_t)x;
        if (T::YW) rec[T::Y + at] = (uint8_t)y;
    }
    uint32_t *const h = (uint32_t *)(rec + T::H);
    if (T::MINS) for (int i = 0; i < 3; ++i) h[32*i + r] = gl_u32(b + 4 + 4*i);
    if (TY == GL_3S) h[r] = gl_u32(b + 106);
    if (TY == GL_4XS) { h[r] = gl_u32(b + 4); ((uint16_t *)(h + 32))[r] = (uint16_t)(b[2] | b[3] << 8); }
    if (T::MINS) ((uint32_t *)(rec + T::D))[r] = gl_u32(b); else ((uint16_t *)(rec + T::D))[r] = (uint16_t)(b[0] | b[1] << 8);
}

// ---- decoding ------------------------------------------------------------------------------
GL_HD uint32_t gl_bytes(uint32_t a, uint32_t b, uint32_t s) {      // the 8 bytes of b:a chosen by 4 numbers of 3 bits, 4 bits apart
#ifdef __CUDA_ARCH__
    return __byte_perm(a, b, s);
#else
    const uint64_t v = (uint64_t)b << 32 | a; uint32_t r = 0;
    for (int i = 0; i < 4; ++i) r |= (uint32_t)((v >> (8*((s >> 4*i) & 7))) & 0xFF) << 8*i;
    return r;
#endif
}
GL_HD uint32_t gl_mask4(uint32_t s) {                              // bits 0-3 -> bytes 0xFF where set
    const uint32_t t = (s & 15u)*0x10204080u;
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ON_CPU__)
    uint32_t r; asm("prmt.b32 %0, %1, %1, 0xBA98;" : "=r"(r) : "r"(t)); return r;
#else
    return ((t >> 7) & 0x01010101u)*0xFFu;
#endif
}
GL_HD uint32_t gl_odd(uint32_t k) {                                // 7 signs: the eighth makes the number of ones even
#ifdef __CUDA_ARCH__
    return (k & 127u) | (__popc(k & 127u) & 1) << 7;
#else
    return (k & 127u) | ((0x6996u >> (((k & 127u) ^ (k & 127u) >> 4) & 15u)) & 1u) << 7;
#endif
}
GL_HD uint32_t gl_flip(uint32_t v, uint32_t f) { return (v ^ f) + (f & 0x01010101u); }    // bytes v > 0, negated where f is 0xFF
GL_HD uint32_t gl_nl4(uint32_t n) {                                // 4 numbers of 4 bits -> the values of IQ4_XS
    const uint32_t i = n & 0x7777u, hi = gl_bytes(0x0000FF00u, 0u, (n >> 3) & 0x1111u);
    return (gl_bytes(0xBFAD9881u, 0xF6EADDCFu, i) & ~hi) | (gl_bytes(0x26190D01u, 0x71594535u, i) & hi);
}

struct gl_lraw { uint32_t m[4], x, y, h; };        // what a row says of a sub-block; h: 32 or 64 values of scales, see gl_low_h
// The scale (and min << 8) of sub-block B from the header of the row.
template <int TY> GL_HD uint32_t gl_low_h(const uint8_t *rec, int B, int r) {
    typedef gl_lt<TY> T;
    const uint32_t *const h = (const uint32_t *)(rec + T::H);
    if (TY == GL_3S) return (h[r] >> (4*B)) & 15;
    if (TY == GL_4XS) return ((h[r] >> (4*B)) & 15) | (((uint32_t)((const uint16_t *)(h + 32))[r] >> (2*B)) & 3) << 4;
    if (T::MINS) {
        const uint32_t s = h[r], m = h[32 + r], e = h[64 + r];
        const int j = 8*(B & 3);
        const uint32_t sc = B < 4 ? (s >> j) & 63 : ((e >> j) & 15) | ((s >> (j + 6)) & 3) << 4;
        const uint32_t mn = B < 4 ? (m >> j) & 63 : ((e >> (j + 4)) & 15) | ((m >> (j + 6)) & 3) << 4;
        return sc | mn << 8;
    }
    return 0;
}
template <int TY> GL_HD gl_lraw gl_low_load(const uint8_t *rec, int B, int r) {
    typedef gl_lt<TY> T;
    gl_lraw o = {{0, 0, 0, 0}, 0, 0, 0};
    const int at = 32*B + r;
#ifdef __CUDA_ARCH__
    if (T::MAIN == 16)     { const uint4 v = ((const uint4 *)rec)[at]; o.m[0] = v.x; o.m[1] = v.y; o.m[2] = v.z; o.m[3] = v.w; }
    else if (T::MAIN == 8) { const uint2 v = ((const uint2 *)rec)[at]; o.m[0] = v.x; o.m[1] = v.y; }
    else o.m[0] = ((const uint32_t *)rec)[at];
#else
    for (int i = 0; i < T::MAIN/4; ++i) o.m[i] = ((const uint32_t *)rec)[at*(T::MAIN/4) + i];
#endif
    if (T::XW == 4) o.x = ((const uint32_t *)(rec + T::X))[at];
    else if (T::XW == 2) o.x = ((const uint16_t *)(rec + T::X))[at];
    else if (T::XW == 1) o.x = rec[T::X + at];
    if (T::YW) o.y = rec[T::Y + at];
    o.h = gl_low_h<TY>(rec, B, r);
    return o;
}
// The table of groups: 2^n entries of 8 values (IQ2), of 4 (IQ3) or of 8 numbers of 4 bits (IQ1_S).
GL_HD constexpr int gl_low_lut(int t) { return t == GL_2XXS ? 2048 : t == GL_2XS ? 4096 : t == GL_2S || t == GL_1S ? 8192 : t == GL_3XXS ? 1024 : t == GL_3S ? 2048 : 0; }

// The 32 values as signed bytes, in order, and the scales of the two halves.  Value = d*UNIT*k*v; with mins, dmin*mn less.
struct gl_lval { uint32_t v[8]; int k[2], mn; };
template <int TY> GL_HD gl_lval gl_low_dec(const gl_lraw &w, const uint8_t *lut) {
    typedef gl_lt<TY> T;
    gl_lval o; o.mn = 0;
    const auto at4 = [&](uint32_t i) { return *(const uint32_t *)(lut + 4*i); };
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int e = 0; e < 4; ++e) {                  // 8 values
        uint32_t a, b;
        if (T::MINS) {
            const auto q = [&](int t) { uint32_t v = (w.m[t & 3] >> (t & 4)) & 0x0F0F0F0Fu; if (TY == GL_Q5K) v |= ((w.x >> t) & 0x01010101u) << 4; return v; };
            a = q(2*e); b = q(2*e + 1);
        } else if (TY == GL_4XS) { a = gl_nl4(w.m[e]); b = gl_nl4(w.m[e] >> 16); }
        else if (TY == GL_1S) {
            const uint32_t i = ((w.m[0] >> 8*e) & 255) | ((w.x >> 3*e) & 7) << 8, u = at4(i), f = w.x & 0x8000u ? 0xF7F7F7F7u : 0xF9F9F9F9u;
            a = gl_addb((u & 0x0F0F0F0Fu) << 3, f); b = gl_addb((u >> 1) & 0x78787878u, f);
        } else {
            uint32_t s;
            if (TY == GL_3XXS || TY == GL_3S) {
                const uint32_t g = w.m[e >> 1] >> (16*(e & 1));
                uint32_t i = g & 255, j = (g >> 8) & 255;
                if (TY == GL_3S) { i |= ((w.y >> 2*e) & 1) << 8; j |= ((w.y >> (2*e + 1)) & 1) << 8; s = (w.x >> 8*e) & 255; }
                else s = gl_odd(w.x >> 7*e);
                a = at4(i); b = at4(j);
            } else {
                uint32_t i;
                if (TY == GL_2XS)       { const uint32_t g = (w.m[e >> 1] >> (16*(e & 1))) & 0xFFFFu; i = g & 511; s = gl_odd(g >> 9); }
                else if (TY == GL_2S)   { i = ((w.m[0] >> 8*e) & 255) | ((w.x >> 2*e) & 3) << 8; s = (w.m[1] >> 8*e) & 255; }
                else                    { i = (w.m[0] >> 8*e) & 255; s = gl_odd(w.m[1] >> 7*e); }
#ifdef __CUDA_ARCH__
                const uint2 g = ((const uint2 *)lut)[i]; a = g.x; b = g.y;
#else
                a = at4(2*i); b = at4(2*i + 1);
#endif
            }
            a = gl_flip(a, gl_mask4(s)); b = gl_flip(b, gl_mask4(s >> 4));
        }
        o.v[2*e] = a; o.v[2*e + 1] = b;
    }
    if (T::MINS)           { o.k[0] = o.k[1] = (int)(w.h & 255); o.mn = (int)(w.h >> 8); }
    else if (TY == GL_4XS) o.k[0] = o.k[1] = (int)w.h - 32;
    else if (TY == GL_3S)  o.k[0] = o.k[1] = 2*(int)w.h + 1;
    else if (TY == GL_1S)  o.k[0] = o.k[1] = 2*(int)((w.x >> 12) & 7) + 1;
    else if (TY == GL_2XXS) o.k[0] = o.k[1] = 2*(int)(w.m[1] >> 28) + 1;
    else if (TY == GL_3XXS) o.k[0] = o.k[1] = 2*(int)(w.x >> 28) + 1;
    else { const uint32_t s = TY == GL_2XS ? w.x : w.y; o.k[0] = 2*(int)(s & 15) + 1; o.k[1] = 2*(int)((s >> 4) & 15) + 1; }
    return o;
}
}
