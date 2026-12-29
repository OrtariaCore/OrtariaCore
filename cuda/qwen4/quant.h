// 4-bit weights of the draft, host side.  Blocks of Q4_K as GGUF writes them, then rows of the selector's codebooks.
// The scale and the offset of 32 weights come from a search over a few steps, each refined by weighted least squares, as
// ggml does it (MIT, Copyright (c) 2023-2026 The ggml authors), see licenses/.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace q4 {
static inline uint16_t half_of(float v) {                    // to nearest, for values of a scale: positive, below 65504
    uint32_t u; memcpy(&u, &v, 4);
    const uint32_t s = u >> 16 & 0x8000; const int e = (int)(u >> 23 & 255) - 112; uint32_t m = u & 0x7fffff;
    if (e >= 31) return (uint16_t)(s | 0x7bff);
    if (e <= 0) { if (e < -10) return (uint16_t)s; m |= 0x800000; const int k = 14 - e; return (uint16_t)(s | ((m + (1u << (k - 1)) - !(m >> k & 1)) >> k)); }
    return (uint16_t)(s | std::min<uint32_t>(((uint32_t)e << 10 | m >> 13) + ((m & 0x1fff) + (m >> 13 & 1) > 0x1000), 0x7bff));
}
static inline float half_to(uint16_t h) {
    const int e = h >> 10 & 31; const float m = (float)(h & 1023);
    const float v = e ? std::ldexp(1024.0f + m, e - 25) : std::ldexp(m, -24);
    return h & 0x8000 ? -v : v;
}
// 32 weights as scale*q - low, q in 0..15
static inline void fit(const float *x, float &scale, float &low) {
    float a = 0, b = x[0], ss = 0, w[32];
    for (int i = 0; i < 32; ++i) { a = std::min(a, x[i]); b = std::max(b, x[i]); ss += x[i]*x[i]; }
    scale = low = 0;
    if (b <= a) { low = -a; return; }
    const float av = std::sqrt(ss/32); float sw = 0, sx = 0;
    for (int i = 0; i < 32; ++i) { w[i] = av + std::fabs(x[i]); sw += w[i]; sx += w[i]*x[i]; }
    float best = 1e30f;
    for (int step = 0; step < 14; ++step) {
        const float inv = (step ? 13.6f + 0.2f*step : 15.0f)/(b - a);
        float sl = 0, sll = 0, sxl = 0, q[32];
        for (int i = 0; i < 32; ++i) { const int l = std::min(15, (int)(inv*(x[i] - a) + 0.5f)); q[i] = (float)l; const float wl = w[i]*l; sl += wl; sll += wl*l; sxl += wl*x[i]; }
        const float D = sw*sll - sl*sl;
        if (!(D > 0)) continue;
        float s = (sw*sxl - sx*sl)/D, m = (sll*sx - sl*sxl)/D, e = 0;
        if (m > 0) { m = 0; s = sll > 0 ? sxl/sll : 0; }
        for (int i = 0; i < 32; ++i) { const float d = s*q[i] + m - x[i]; e += w[i]*d*d; }
        if (e < best) { best = e; scale = s; low = -m; }
    }
}
// 256 weights -> 144 bytes: d, dmin, 8 scales and 8 offsets of 6 bits, codes
static inline void block(const float *x, uint8_t *b) {
    float s[8], m[8], ts = 0, tm = 0; int is[8], im[8];
    for (int i = 0; i < 8; ++i) { fit(x + 32*i, s[i], m[i]); ts = std::max(ts, s[i]); tm = std::max(tm, m[i]); }
    const uint16_t hd = half_of(ts/63), hm = half_of(tm/63); const float d = half_to(hd), dm = half_to(hm);
    memset(b, 0, 144); memcpy(b, &hd, 2); memcpy(b + 2, &hm, 2);
    uint8_t *const u = b + 4, *const c = b + 16;
    for (int i = 0; i < 8; ++i) {
        is[i] = d > 0 ? std::min(63, (int)(s[i]/d + 0.5f)) : 0; im[i] = dm > 0 ? std::min(63, (int)(m[i]/dm + 0.5f)) : 0;
        if (i < 4) { u[i] |= (uint8_t)is[i]; u[4 + i] |= (uint8_t)im[i]; }
        else { u[4 + i] |= (uint8_t)((is[i] & 15) | (im[i] & 15) << 4); u[i - 4] |= (uint8_t)(is[i] >> 4 << 6); u[i] |= (uint8_t)(im[i] >> 4 << 6); }
        const float a = d*is[i], z = dm*im[i], inv = a > 0 ? 1/a : 0;
        for (int k = 0; k < 32; ++k) { const int q = std::max(0, std::min(15, (int)std::floor((x[32*i + k] + z)*inv + 0.5f))); c[32*(i >> 1) + k] |= (uint8_t)(i & 1 ? q << 4 : q); }
    }
}
static inline void unblock(const uint8_t *b, float *x) {
    uint16_t hd, hm; memcpy(&hd, b, 2); memcpy(&hm, b + 2, 2); const float d = half_to(hd), dm = half_to(hm);
    const uint8_t *const u = b + 4, *const c = b + 16;
    for (int i = 0; i < 8; ++i) {
        const int s = i < 4 ? u[i] & 63 : (u[4 + i] & 15) | (u[i - 4] >> 6) << 4, m = i < 4 ? u[4 + i] & 63 : u[4 + i] >> 4 | (u[i] >> 6) << 4;
        for (int k = 0; k < 32; ++k) { const int q = c[32*(i >> 1) + k] >> (i & 1 ? 4 : 0) & 15; x[32*i + k] = d*s*q - dm*m; }
    }
}
// A row of a codebook: 256 codes of 4 bits, q - 8, then 8 half scales
enum { CODE = 144 };
static inline void code(const float *x, uint8_t *row) {
    memset(row, 0, CODE);
    for (int i = 0; i < 8; ++i) {
        const float *const v = x + 32*i; float top = 0, scale = 0, best = 1e30f;
        for (int k = 0; k < 32; ++k) if (std::fabs(v[k]) > std::fabs(top)) top = v[k];
        for (int step = 0; step < 14 && top != 0; ++step) {
            const float inv = -(6.7f + 0.1f*step)/top; float xl = 0, ll = 0;
            for (int k = 0; k < 32; ++k) { const float l = std::max(-8.0f, std::min(7.0f, std::floor(v[k]*inv + 0.5f))); xl += v[k]*l; ll += l*l; }
            if (!(ll > 0)) continue;
            const float e = -xl*xl/ll;                       // error of the best scale for these codes, less the squares of x
            if (e < best) { best = e; scale = xl/ll; }
        }
        const uint16_t h = half_of(scale); const float s = half_to(h), inv = s != 0 ? 1/s : 0;
        memcpy(row + 128 + 2*i, &h, 2);
        for (int k = 0; k < 32; ++k) { const int q = (int)std::max(-8.0f, std::min(7.0f, std::floor(v[k]*inv + 0.5f))) + 8, at = 32*i + k; row[at >> 1] |= (uint8_t)(at & 1 ? q << 4 : q); }
    }
}
static inline void uncode(const uint8_t *row, float *x) {
    for (int i = 0; i < 256; ++i) { uint16_t h; memcpy(&h, row + 128 + 2*(i >> 5), 2); x[i] = ((row[i >> 1] >> (i & 1 ? 4 : 0) & 15) - 8)*half_to(h); }
}
}  // namespace q4
