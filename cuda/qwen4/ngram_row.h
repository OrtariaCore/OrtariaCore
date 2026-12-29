/* A row of the n-gram table in IQ4_NL: blocks of 32 values, a half and 16 bytes.  Same values as ggml's.
 * The format and the levels come from the MIT-licensed ggml.  Copyright (c) 2023-2026 The ggml authors, see licenses/. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline float qwen4_ngram_half(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    float f;
    if (e == 0) { f = (float)m*(1.0f/16777216.0f); return s ? -f : f; }        /* also zero */
    const uint32_t b = s | (e == 31u ? 0x7F800000u : (e + 112u) << 23) | m << 13;
    memcpy(&f, &b, 4);
    return f;
}
static inline void qwen4_ngram_iq4_nl(const uint8_t *row, float *out, size_t n) {
    static const int8_t level[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (size_t b = 0; b < n/32; ++b, row += 18, out += 32) {
        uint16_t h;
        memcpy(&h, row, 2);
        const float d = qwen4_ngram_half(h);
        for (int j = 0; j < 16; ++j) { out[j] = d*(float)level[row[2 + j] & 15]; out[16 + j] = d*(float)level[row[2 + j] >> 4]; }
    }
}
