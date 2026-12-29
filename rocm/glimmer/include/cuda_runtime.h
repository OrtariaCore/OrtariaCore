// The CUDA names that ds4_glimmer_cuda.cu and cuda/glimmer/* use, over HIP.  Only for ds4_glimmer_rocm.cu: this directory comes
// first in its include path, and nothing else of the ROCm build sees it (ds4_rocm.h has its own names).
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstring>
#include <algorithm>

typedef hipStream_t cudaStream_t; typedef hipEvent_t cudaEvent_t; typedef hipError_t cudaError_t;
typedef hipGraph_t cudaGraph_t; typedef hipGraphExec_t cudaGraphExec_t; typedef hipDeviceProp_t cudaDeviceProp;
#define cudaSuccess                     hipSuccess
#define cudaGetErrorString              hipGetErrorString
#define cudaGetLastError                hipGetLastError
#define cudaStreamCreateWithFlags       hipStreamCreateWithFlags
#define cudaStreamNonBlocking           hipStreamNonBlocking
#define cudaStreamSynchronize           hipStreamSynchronize
#define cudaStreamDestroy               hipStreamDestroy
#define cudaStreamBeginCapture          hipStreamBeginCapture
#define cudaStreamEndCapture            hipStreamEndCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaGraphInstantiate(e, g, f)   hipGraphInstantiate(e, g, nullptr, nullptr, 0)
#define cudaGraphLaunch                 hipGraphLaunch
#define cudaGraphDestroy                hipGraphDestroy
#define cudaGraphExecDestroy            hipGraphExecDestroy
#define cudaDeviceSynchronize           hipDeviceSynchronize
#define cudaEventCreate                 hipEventCreate
#define cudaEventRecord                 hipEventRecord
#define cudaMalloc                      hipMalloc
#define cudaFree                        hipFree
#define cudaMemGetInfo                  hipMemGetInfo
#define cudaHostAlloc                   hipHostMalloc
#define cudaHostAllocDefault            hipHostMallocDefault
#define cudaHostAllocWriteCombined      hipHostMallocWriteCombined
#define cudaFreeHost                    hipHostFree
#define cudaMemcpy                      hipMemcpy
#define cudaMemcpyAsync                 hipMemcpyAsync
#define cudaMemsetAsync                 hipMemsetAsync
#define cudaMemcpyHostToDevice          hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost          hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice        hipMemcpyDeviceToDevice
#define cudaGetDeviceCount              hipGetDeviceCount
#define cudaGetDevice                   hipGetDevice
#define cudaGetDeviceProperties         hipGetDeviceProperties

#ifndef __align__
#define __align__(n) __attribute__((aligned(n)))
#endif
#ifndef __restrict__
#define __restrict__ __restrict
#endif
// Device code has the bit operations of a card, the host pass the plain ones: what low.h asks with this name.
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
#define __CUDA_ARCH__ 860
#endif
#include "../prims.cuh"
// The shuffles of HIP want 64-bit masks, and go through a loop over them when they are checked.
#undef __shfl_xor_sync
#define __shfl_xor_sync(mask, v, o) gla_shfl_xor(v, o)
#undef __any_sync
#define __any_sync(mask, p) __any(p)
#undef __cvta_generic_to_shared
#define __cvta_generic_to_shared(p) gla_lds(p)
