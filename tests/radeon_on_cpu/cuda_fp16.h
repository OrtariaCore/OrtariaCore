#pragma once
#include "cuda_runtime.h"
#include "../cuda_on_cpu/cuda_fp16.h"
static inline half2 __float22half2_rn(float2 v) { return {__float2half_rn(v.x), __float2half_rn(v.y)}; }
