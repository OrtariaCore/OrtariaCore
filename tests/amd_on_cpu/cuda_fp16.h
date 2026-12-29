#pragma once
#include "cuda_runtime.h"
#include "../cuda_on_cpu/cuda_fp16.h"
typedef half __half; typedef half2 __half2;
static inline float __low2float(half2 h) { return __half2float(h.x); }
static inline float __high2float(half2 h) { return __half2float(h.y); }
static inline half2 __floats2half2_rn(float a, float b) { return {__float2half_rn(a), __float2half_rn(b)}; }
static inline half2 __hsub2(half2 a, half2 b) { return __floats2half2_rn(__half2float(a.x) - __half2float(b.x), __half2float(a.y) - __half2float(b.y)); }
static inline half2 __hmul2(half2 a, half2 b) { return __floats2half2_rn(__half2float(a.x)*__half2float(b.x), __half2float(a.y)*__half2float(b.y)); }
static inline unsigned short __half_as_ushort(half h) { return h.v; }
static inline half __ushort_as_half(unsigned short v) { half h; h.v = v; return h; }
