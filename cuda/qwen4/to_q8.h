/* Rows of Q4_K written again in Q8_0, on the host: the mixers of the predictor become the type the trunk has, and run
 * through the same kernels.  Block layouts: ggml (MIT, Copyright (c) 2023-2026 The ggml authors, see licenses/). */
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

static inline float qx_from_half(uint16_t h) {
    const int e = h >> 10 & 31, m = h & 1023;
    const float v = e ? ldexpf((float)(m + 1024), e - 25) : ldexpf((float)m, -24);
    return h >> 15 ? -v : v;
}
static inline uint16_t qx_to_half(float v) {                  /* 0 <= v < 65504, to the nearest */
    if (v < 6.103515625e-05f) return (uint16_t)lrintf(ldexpf(v, 24));
    int e; const float f = frexpf(v, &e);                    /* v = f 2^e, f in [1/2, 1) */
    return (uint16_t)(((e + 14) << 10) + lrintf(ldexpf(f, 11)) - 1024);      /* a carry goes to the exponent, as it should */
}
static inline void qx_q4k_floats(const uint8_t *b, float *x) {                /* 144 bytes -> 256 values */
    uint16_t d, dmin; memcpy(&d, b, 2); memcpy(&dmin, b + 2, 2);
    const uint8_t *s = b + 4, *q = b + 16;
    const float scale = qx_from_half(d), low = qx_from_half(dmin);
    for (int j = 0; j < 8; ++j) {
        const int a = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | (s[j - 4] >> 6) << 4;
        const int m = j < 4 ? s[j + 4] & 63 : s[j + 4] >> 4 | (s[j] >> 6) << 4;
        for (int i = 0; i < 32; ++i) x[j*32 + i] = scale*a*(q[(j/2)*32 + i] >> (j & 1)*4 & 15) - low*m;
    }
}
static inline void qx_floats_q8(const float *x, uint8_t *b) {                 /* 32 values -> 34 bytes */
    float most = 0.0f;
    for (int i = 0; i < 32; ++i) most = fmaxf(most, fabsf(x[i]));
    const uint16_t h = qx_to_half(most/127.0f); const float d = qx_from_half(h);
    memcpy(b, &h, 2);
    for (int i = 0; i < 32; ++i) { const float v = d > 0.0f ? rintf(x[i]/d) : 0.0f; b[2 + i] = (uint8_t)(int8_t)(v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v); }
}
static inline void qx_q4k_q8(const uint8_t *from, uint8_t *to, size_t values) {
    float x[256];
    for (size_t n = 0; n < values; n += 256, from += 144) {
        qx_q4k_floats(from, x);
        for (int i = 0; i < 256; i += 32, to += 34) qx_floats_q8(x + i, to);
    }
}
