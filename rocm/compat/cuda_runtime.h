// What the packed kernels ask of <cuda_runtime.h>, on HIP.  Only the rules for Radeon cards put this directory in the include path.
#pragma once
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <type_traits>
#include "../ds4_rocm_names.h"
#include <hip/hip_fp16.h>

#include "../ds4_amd_math.cuh"
