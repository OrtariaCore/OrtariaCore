// Packed records for the low-bit GGUF types, host side.
//
// A record holds 32 rows x 256 columns in exactly 32 times the bytes of the GGUF block, laid out so that lane r of a
// warp reads row r with aligned 16-byte loads and nothing has to be summed between lanes.  Lossless: only bits move.
//   codes    n bits for 8 weights, 32 codes a row = n words a row, words[w][row] in groups of 4 (then 2, then 1)
//   scales   per row, then the block scale d
// The block formats and tables come from the MIT-licensed ggml.  Copyright (c) 2023-2026 The ggml authors, see licenses/.
// Repacking low-bit blocks before use follows Strata 0.2.42 (MIT, Copyright (c) 2026 Niko1221 and the Strata
// contributors), whose records keep one row; the layout and the kernels here are ours.
#pragma once
#include <cstdint>
#include <cstring>

// GGUF type -> type of a packed tensor in our files: 1000 + type.
#define M5R_BASE 1000
enum { M5R_Q8_0 = 8, M5R_Q3_K = 11, M5R_Q4_K = 12, M5R_Q5_K = 13, M5R_Q6_K = 14, M5R_IQ2_XXS = 16, M5R_IQ2_XS = 17, M5R_IQ3_XXS = 18, M5R_IQ1_S = 19, M5R_IQ3_S = 21, M5R_IQ2_S = 22, M5R_IQ4_XS = 23, M5R_IQ1_M = 29, M5R_BF16 = 30 };

// bytes for 256 weights, 0 when the type has no record
static inline uint32_t m5r_block_bytes(int type) {
    switch (type) {
    case M5R_Q8_0: return 272; case M5R_Q3_K: return 110; case M5R_IQ1_S: return 50; case M5R_Q4_K: return 144; case M5R_Q5_K: return 176; case M5R_Q6_K: return 210; case M5R_IQ2_XXS: return 66; case M5R_IQ2_XS: return 74; case M5R_IQ3_XXS: return 98;
    case M5R_IQ3_S: return 110; case M5R_IQ2_S: return 82; case M5R_IQ4_XS: return 136; case M5R_IQ1_M: return 56; case M5R_BF16: return 512;
    default: return 0;
    }
}
// words of codes in a row of a record
static inline int m5r_words(int type) {
    switch (type) {
    case M5R_Q8_0: return 64; case M5R_Q3_K: return 24; case M5R_IQ1_S: return 11; case M5R_Q4_K: case M5R_IQ4_XS: return 32; case M5R_Q5_K: return 40; case M5R_Q6_K: return 48; case M5R_IQ2_XXS: return 15; case M5R_IQ2_XS: return 16; case M5R_IQ3_XXS: return 23;
    case M5R_IQ3_S: return 26; case M5R_IQ2_S: return 18; case M5R_IQ1_M: return 12; default: return 0;
    }
}
// where word w of a row starts: groups of 4 words, then 2, then 1, each group interleaved over the 32 rows
static inline uint32_t m5r_word_at(int nw, int w, int row) {
    const int full = nw & ~3;
    if (w < full) return (uint32_t)((w >> 2)*512 + row*16 + (w & 3)*4);
    if ((nw & 2) && w < full + 2) return (uint32_t)(full*128 + row*8 + (w - full)*4);
    return (uint32_t)((nw & ~1)*128 + row*4);
}

// src: the block of row 0; the next row is `stride` bytes further.
static inline void m5r_pack(int type, const uint8_t *src, uint64_t stride, uint8_t *rec) {
    const int nw = m5r_words(type);
    const auto put = [&](int row, int w, uint32_t v) { memcpy(rec + m5r_word_at(nw, w, row), &v, 4); };
    uint8_t *const tail = rec + (size_t)nw*128;
    const auto u16 = [](const uint8_t *p) { return (uint32_t)(p[0] | p[1] << 8); };
    for (int r = 0; r < 32; ++r) {
        const uint8_t *b = src + r*stride;
        uint32_t w[65] = {};
        const int n = nw;                              // bits of a code = words of a row
        const auto code = [&](int i, uint64_t v) {
            const int at = n*i, s = at & 31;
            w[at >> 5] |= (uint32_t)(v << s);
            if (s + n > 32) w[(at >> 5) + 1] |= (uint32_t)(v >> (32 - s));
        };
        uint32_t d = 0, sc[2] = {}, q3[4] = {};
        switch (type) {
        case M5R_IQ2_XXS: d = u16(b);
            for (int i = 0; i < 8; ++i) {
                const uint8_t *p = b + 2 + 8*i; uint32_t a; memcpy(&a, p + 4, 4);
                for (int j = 0; j < 4; ++j) code(4*i + j, p[j] | ((a >> 7*j) & 127) << 8);
                sc[0] |= (a >> 28) << 4*i;
            } break;
        case M5R_IQ3_XXS: d = u16(b);
            for (int i = 0; i < 8; ++i) {
                uint32_t a; memcpy(&a, b + 66 + 4*i, 4);
                for (int j = 0; j < 4; ++j) code(4*i + j, b[2 + 8*i + 2*j] | b[2 + 8*i + 2*j + 1] << 8 | ((a >> 7*j) & 127) << 16);
                sc[0] |= (a >> 28) << 4*i;
            } break;
        case M5R_IQ2_XS: d = u16(b);
            for (int i = 0; i < 32; ++i) code(i, u16(b + 2 + 2*i));
            memcpy(sc, b + 66, 8); break;
        case M5R_IQ2_S: d = u16(b);
            for (int i = 0; i < 32; ++i) code(i, b[2 + i] | (uint32_t)((b[66 + i/4] >> 2*(i & 3)) & 3) << 8 | (uint32_t)b[34 + i] << 10);
            memcpy(sc, b + 74, 8); break;
        case M5R_IQ3_S: d = u16(b);
            for (int i = 0; i < 32; ++i) {
                const uint32_t h = b[66 + i/4] >> 2*(i & 3);
                code(i, b[2 + 2*i] | (h & 1) << 8 | (uint32_t)b[3 + 2*i] << 9 | ((h >> 1) & 1) << 17 | (uint32_t)b[74 + i] << 18);
            }
            memcpy(sc, b + 106, 4); break;
        case M5R_IQ1_S: d = u16(b);                                         // 8 scales of 3 bits, then 8 signs of the shift
            for (int i = 0; i < 8; ++i) {
                const uint32_t h = u16(b + 34 + 2*i);
                for (int j = 0; j < 4; ++j) code(4*i + j, b[2 + 4*i + j] | ((h >> 3*j) & 7) << 8);
                sc[0] |= ((h >> 12) & 7) << 3*i | (h >> 15) << (24 + i);
            } break;
        case M5R_Q3_K: d = u16(b + 108);                                    // 32 weights: 2 words of low bits, then a word of high bits, inverted
            for (int i = 0; i < 256; ++i) {
                const int g = i >> 5, k = i & 31, at = 8*(k & 3);
                w[3*g + (k >> 4)] |= (uint32_t)((b[32 + (i >> 7)*32 + k] >> 2*(g & 3)) & 3) << (at + 2*((k & 15) >> 2));
                w[3*g + 2] |= (uint32_t)(~(b[k] >> g) & 1) << (at + (k >> 2));
            }
            for (int i = 0; i < 16; ++i) {                                  // 16 scales of 6 bits
                const uint8_t *u = b + 96; const uint32_t v = (i < 8 ? u[i] & 15 : u[i - 8] >> 4) | ((u[8 + (i & 3)] >> 2*(i >> 2)) & 3) << 4;
                const int p = 6*i, q = p >> 5; q3[q] |= v << (p & 31); if ((p & 31) > 26) q3[q + 1] |= v >> (32 - (p & 31));
            } break;
        case M5R_IQ1_M: {
            uint64_t s = 0;
            for (int i = 0; i < 32; ++i) code(i, b[i] | (uint32_t)((b[32 + i/2] >> 4*(i & 1)) & 15) << 8);
            for (int i = 0; i < 4; ++i) { const uint32_t v = u16(b + 48 + 2*i); s |= (uint64_t)(v & 0xFFF) << 12*i; d |= (v >> 12) << 4*i; }
            memcpy(sc, &s, 8); } break;                                     // 16 scales of 3 bits
        case M5R_IQ4_XS: d = u16(b); {
            uint64_t s = 0;
            for (int i = 0; i < 8; ++i) s |= (uint64_t)(((b[4 + i/2] >> 4*(i & 1)) & 15) | ((u16(b + 2) >> 2*i) & 3) << 4) << 6*i;
            memcpy(sc, &s, 8);
            // 32 weights: 4 words of 8 numbers in order
            for (int i = 0; i < 8; ++i) for (int k = 0; k < 32; ++k) {
                const uint8_t q = b[8 + 16*i + (k & 15)];
                w[4*i + (k >> 3)] |= (uint32_t)(k < 16 ? q & 15 : q >> 4) << 4*(k & 7);
            } } break;
        case M5R_Q6_K:                                                      // two halves of 128 weights: 16 words of low bits, then 8 of high bits
            for (int i = 0; i < 256; ++i) {                                 // the numbers are kept with bit 5 inverted: the kernels extend it as a sign
                const int g = i >> 5, k = i & 31, a = (g >> 2)*24, u = g & 3;
                const uint32_t q = b[(g >> 2)*64 + (u & 1)*32 + k], h = b[128 + (g >> 2)*32 + k];
                const uint32_t v = (((u & 2) ? q >> 4 : q & 15) | ((h >> 2*u) & 3) << 4) ^ 32;
                w[a + 4*u + (k >> 3)] |= (v & 15) << (8*(k & 3) + (k & 4));
                w[a + 16 + 2*u + (k >> 4)] |= (v >> 4) << (8*(k & 3) + 2*((k & 15) >> 2));
            }
            memcpy(tail + 16*r, b + 192, 16); memcpy(tail + 512 + 2*r, b + 208, 2);
            break;
        case M5R_Q5_K: case M5R_Q4_K: {
            const uint8_t *const qs = b + (type == M5R_Q5_K ? 48 : 16);
            if (type == M5R_Q5_K)                                           // the fifth bit: a word for 32 weights, after the low ones
                for (int i = 0; i < 256; ++i) w[32 + (i >> 5)] |= (uint32_t)((b[16 + (i & 31)] >> (i >> 5)) & 1) << (8*(i & 3) + ((i & 31) >> 2));
            uint64_t s = 0, m = 0;
            for (int i = 0; i < 8; ++i) {
                uint32_t t[3]; memcpy(t, b + 4, 12);
                const uint8_t *u = b + 4;
                const uint32_t a = i < 4 ? u[i] & 63 : (u[8 + i - 4] & 15) | (u[i - 4] >> 6) << 4, c = i < 4 ? u[4 + i] & 63 : (u[8 + i - 4] >> 4) | (u[i] >> 6) << 4;
                s |= (uint64_t)a << 6*i; m |= (uint64_t)c << 6*i;
                for (int k = 0; k < 32; ++k) {                              // weights 0-3 in the low halves, 4-7 in the high ones
                    const uint8_t q = qs[32*(i >> 1) + k]; const uint32_t v = i & 1 ? q >> 4 : q & 15;
                    w[4*i + (k >> 3)] |= v << (8*(k & 3) + (k & 4));
                }
            }
            uint32_t t[4]; memcpy(&t[0], b, 4); t[1] = (uint32_t)s; t[2] = (uint32_t)m; t[3] = (uint32_t)(s >> 32) | (uint32_t)(m >> 32) << 16;
            memcpy(tail + 16*r, t, 16); } break;
        case M5R_Q8_0:
            for (int i = 0; i < 8; ++i) { memcpy(&w[8*i], b + 34*i + 2, 32); memcpy(tail + 16*r + 2*i, b + 34*i, 2); }
            break;
        }
        for (int i = 0; i < nw; ++i) put(r, i, w[i]);
        const uint16_t d16 = (uint16_t)d;
        switch (type) {
        case M5R_IQ2_XS: case M5R_IQ2_S: memcpy(tail + 8*r, sc, 8); memcpy(tail + 256 + 2*r, &d16, 2); break;
        case M5R_IQ1_M: case M5R_IQ4_XS: memcpy(tail + 4*r, sc, 4); memcpy(tail + 128 + 2*r, &sc[1], 2); memcpy(tail + 192 + 2*r, &d16, 2); break;
        case M5R_Q3_K: memcpy(tail + 8*r, q3, 8); memcpy(tail + 256 + 4*r, &q3[2], 4); memcpy(tail + 384 + 2*r, &d16, 2); break;
        case M5R_IQ1_S: case M5R_IQ2_XXS: case M5R_IQ3_XXS: case M5R_IQ3_S: memcpy(tail + 4*r, sc, 4); memcpy(tail + 128 + 2*r, &d16, 2); break;
        }
    }
}
// A matrix of `rows` rows (a multiple of 32) and `cols` columns (a multiple of 256): records [row/32][col/256].
// BF16 takes any number of rows: 8 weights of each row of a tile of 32, then the next 8; the last tile has fewer lanes.
static inline void m5r_pack_matrix(int type, const uint8_t *src, uint64_t rows, uint64_t cols, uint8_t *dst) {
    if (type == M5R_BF16) {
        for (uint64_t r = 0; r < rows; ++r) {
            const uint64_t t = r/32*32, lanes = rows - t < 32 ? rows - t : 32;
            for (uint64_t i = 0; i < cols/8; ++i) memcpy(dst + t*cols*2 + (i*lanes + r - t)*16, src + r*cols*2 + i*16, 16);
        }
        return;
    }
    const uint32_t bb = m5r_block_bytes(type);
    const uint64_t nr = cols/256, stride = nr*bb;
    for (uint64_t t = 0; t < rows/32; ++t) for (uint64_t c = 0; c < nr; ++c) m5r_pack(type, src + t*32*stride + c*bb, stride, dst + (t*nr + c)*32*bb);
}
