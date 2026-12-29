#pragma once
#include "cuda_runtime.h"
struct half { uint16_t v; }; struct half2 { half x, y; };
static inline float __half2float(half h) { return (float)*(const _Float16 *)&h.v; }
static inline half __float2half_rn(float f) { const _Float16 x = (_Float16)f; half h; memcpy(&h.v, &x, 2); return h; }
static inline float2 __half22float2(half2 h) { return {__half2float(h.x), __half2float(h.y)}; }
