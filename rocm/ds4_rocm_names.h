// The names of the CUDA runtime on HIP: for ds4_rocm.h, and for rocm/compat/cuda_runtime.h, through which the packed kernels
// (cuda/mistral5, cuda/qwen4) are compiled for Radeon cards from the same text as for GeForce.
#pragma once
#include <hip/hip_runtime.h>
#include "../ds4_rocm_memory.h"

#define cudaError_t hipError_t
#define cudaStream_t hipStream_t
#define cudaEvent_t hipEvent_t
#define cudaDeviceProp hipDeviceProp_t
#define cudaMemLocation hipMemLocation

#define cudaSuccess hipSuccess
#define cudaErrorNotSupported hipErrorNotSupported
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaGetLastError hipGetLastError
#define cudaGetErrorString hipGetErrorString

#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDevAttrPageableMemoryAccess hipDeviceAttributePageableMemoryAccess
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeSharedMemPerBlockOptin
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncSetAttribute(func, attr, value) hipFuncSetAttribute((const void *)(func), (attr), (value))
#define cudaMemLocationTypeDevice hipMemLocationTypeDevice

#define cudaMalloc ds4_rocm_malloc
#define cudaMallocHost ds4_rocm_malloc_host
#define cudaMallocManaged ds4_rocm_malloc_managed
#define cudaFree hipFree
#define cudaFreeHost hipFreeHost
#define cudaMemset hipMemset
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemGetInfo ds4_rocm_mem_get_info
#define cudaMemsetAsync hipMemsetAsync

#define cudaHostRegister hipHostRegister
#define cudaHostUnregister hipHostUnregister
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaHostRegisterMapped hipHostRegisterMapped
#define cudaHostRegisterReadOnly hipHostRegisterReadOnly

#define cudaMemAdvise(p1, p2, p3, p4) hipMemAdvise(p1, p2, p3, p4.id)
#define cudaMemPrefetchAsync(devPtr, count, location, flags, stream) hipMemPrefetchAsync(devPtr, count, location.id, stream)
#define cudaMemAdviseSetReadMostly hipMemAdviseSetReadMostly
#define cudaMemAdviseSetPreferredLocation hipMemAdviseSetPreferredLocation

#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamNonBlocking hipStreamNonBlocking

#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventDisableTiming hipEventDisableTiming

// ---- only used by the packed kernels
#define cudaMemcpyKind hipMemcpyKind
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaStreamCreate hipStreamCreate
#define cudaStreamQuery hipStreamQuery
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaEventQuery ds4_rocm_event_query
#define cudaHostAlloc ds4_rocm_host_alloc
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostRegisterDefault hipHostRegisterDefault
#define cudaGraph_t hipGraph_t
#define cudaGraphExec_t hipGraphExec_t
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#ifndef cudaStreamCaptureStatus
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamIsCapturing hipStreamIsCapturing
#endif
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaGraphInstantiate hipGraphInstantiate
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy

// HIP keeps "not ready" as the last error of the thread: the check after the next launch would take it for a failure.
static inline hipError_t ds4_rocm_event_query(hipEvent_t e) {
    const hipError_t r = hipEventQuery(e);
    if (r == hipErrorNotReady) (void)hipGetLastError();
    return r;
}
// Mapped: the host reads what a kernel writes there while other kernels run, which needs coherent memory.
template <typename T>
static inline hipError_t ds4_rocm_host_alloc(T **ptr, size_t bytes, unsigned flags) {
    if (!ds4_rocm_allocation_fits(bytes, true)) return hipErrorOutOfMemory;
    return hipHostMalloc((void **)ptr, bytes, flags & hipHostMallocMapped ? hipHostMallocMapped | hipHostMallocCoherent : flags);
}

// Waves of 32: HIP asks for masks of 64 bits, the kernels written for NVIDIA give 32.  In the shuffles every lane takes part.
#undef __shfl_sync
#undef __shfl_xor_sync
#undef __shfl_up_sync
#undef __shfl_down_sync
#define __shfl_sync(mask, var, ...) __shfl(var, __VA_ARGS__)
#define __shfl_xor_sync(mask, var, ...) __shfl_xor(var, __VA_ARGS__)
#define __shfl_up_sync(mask, var, ...) __shfl_up(var, __VA_ARGS__)
#define __shfl_down_sync(mask, var, ...) __shfl_down(var, __VA_ARGS__)
#define __ballot_sync(mask, p) ((uint32_t)__ballot(p) & (uint32_t)(mask))
#define __match_any_sync(mask, v) ((uint32_t)__match_any_sync((uint64_t)(mask), v))
