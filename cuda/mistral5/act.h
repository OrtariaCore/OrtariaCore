// Squared ReLU behind a tanh clamp, from operations that give the same bits on the card and on the processor.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__CUDACC__) || defined(__HIPCC__)
#define M5A_FN static __device__ __forceinline__
#define M5A_DIV(a, b) __fdiv_rn(a, b)
#else
#define M5A_FN static inline
#define M5A_DIV(a, b) ((a)/(b))
#endif
#define M5A_L2E2   2.885390081777927f      /* 2/ln 2 */
#define M5A_LN2HI  0.693145751953125f
#define M5A_LN2LO  1.42860682030941723e-6f
#define M5A_ROUND  12582912.0f
#define M5A_C6 (1.0f/720.0f)
#define M5A_C5 (1.0f/120.0f)
#define M5A_C4 (1.0f/24.0f)
#define M5A_C3 (1.0f/6.0f)
// (c*tanh(x/c))^2 for x > 0, else 0; ic = 1/c.  tanh z = -m/(2 + m) with m = exp(-2z) - 1
M5A_FN float m5a_sqrelu(float x, float c, float ic) {
    if (!(x > 0.0f)) return 0.0f;
    const float z = fminf(x*ic, 10.0f), t = fmaf(z, M5A_L2E2, M5A_ROUND), n = t - M5A_ROUND;
    const float s = fmaf(n, M5A_LN2LO, fmaf(n, M5A_LN2HI, -2.0f*z));
    float p = fmaf(M5A_C6, s, M5A_C5); p = fmaf(p, s, M5A_C4); p = fmaf(p, s, M5A_C3); p = fmaf(p, s, 0.5f); p = fmaf(p, s, 1.0f);
    uint32_t b; memcpy(&b, &t, 4); b = (127u - (b & 63u)) << 23;
    float k; memcpy(&k, &b, 4);
    const float m = fmaf(k, p*s, k - 1.0f), v = c*M5A_DIV(-m, 2.0f + m);
    return v*v;
}
