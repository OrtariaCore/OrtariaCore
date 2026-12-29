// The host side of CUDA and HIP that ds4_glimmer_cuda.cu uses, over the memory of the processor, for tests/test_glimmer_amd_pass.py.
#pragma once
#include "cuda_runtime.h"
#include <sys/mman.h>
#include <unordered_map>
static ushort2 make_ushort2(unsigned a, unsigned b) { return {(uint16_t)a, (uint16_t)b}; }
static unsigned long long atomicAdd(unsigned long long *p, unsigned long long v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }       // processes share a launch
typedef int cudaError_t; typedef int cudaEvent_t; typedef void *cudaGraph_t; typedef void *cudaGraphExec_t;
struct cudaDeviceProp { char name[256], gcnArchName[256]; int multiProcessorCount, major, minor; size_t totalGlobalMem; };
struct cudaFuncAttributes {};
enum { cudaSuccess = 0, cudaErrorNoKernelImageForDevice, cudaErrorInvalidDeviceFunction, cudaErrorInvalidKernelImage, cudaErrorMemoryAllocation };
enum { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice, cudaHostAllocDefault, cudaHostAllocWriteCombined, cudaStreamNonBlocking, cudaStreamCaptureModeThreadLocal, cudaFuncAttributeMaxDynamicSharedMemorySize };
static std::unordered_map<void *, size_t> shim_mem;
static int cudaMalloc(void **p, size_t n) {
    *p = mmap(nullptr, n + 1, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (*p == MAP_FAILED) return cudaErrorMemoryAllocation;
    shim_mem[*p] = n + 1; return 0;
}
static int cudaFree(void *p) { munmap(p, shim_mem[p]); shim_mem.erase(p); return 0; }
static int cudaHostAlloc(void **p, size_t n, unsigned) { return cudaMalloc(p, n); }
static int cudaFreeHost(void *p) { return cudaFree(p); }
static int cudaMemcpy(void *d, const void *s, size_t n, int) { memmove(d, s, n); return 0; }
static int cudaMemcpyAsync(void *d, const void *s, size_t n, int, cudaStream_t = 0) { memmove(d, s, n); return 0; }
static int cudaMemset(void *d, int v, size_t n) { memset(d, v, n); return 0; }
static int cudaMemsetAsync(void *d, int v, size_t n, cudaStream_t) { if (v || n < (1 << 20)) memset(d, v, n); return 0; }     // fresh pages are zero
static int cudaMemGetInfo(size_t *left, size_t *all) { *left = *all = (size_t)24 << 30; return 0; }
static const char *cudaGetErrorString(int e) { return e ? "error" : "no error"; }
static int cudaGetLastError() { return 0; }
static int cudaDeviceSynchronize() { return 0; }
static int cudaStreamCreateWithFlags(cudaStream_t *s, unsigned) { *s = 1; return 0; }
static int cudaStreamSynchronize(cudaStream_t) { return 0; }
static int cudaStreamDestroy(cudaStream_t) { return 0; }
// A graph: nothing is recorded, the launches run when they are captured.
static int cudaStreamBeginCapture(cudaStream_t, int) { return 0; }
static int cudaStreamEndCapture(cudaStream_t, cudaGraph_t *g) { *g = (void *)1; return 0; }
static int cudaGraphInstantiate(cudaGraphExec_t *e, cudaGraph_t, unsigned) { *e = nullptr; return 0; }
static int cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { return 0; }
static int cudaGraphDestroy(cudaGraph_t) { return 0; }
static int cudaGraphExecDestroy(cudaGraphExec_t) { return 0; }
static int cudaEventCreate(cudaEvent_t *) { return 0; }
static int cudaEventRecord(cudaEvent_t, cudaStream_t) { return 0; }
static int cudaGetDeviceCount(int *n) { *n = 1; return 0; }
static int cudaGetDevice(int *d) { *d = 0; return 0; }
static int cudaGetDeviceProperties(cudaDeviceProp *c, int) {
    *c = cudaDeviceProp(); strcpy(c->name, "a processor"); strcpy(c->gcnArchName, GLA_GEN == 10 ? "gfx1030" : GLA_GEN == 11 ? "gfx1100" : "gfx1201");
    c->multiProcessorCount = GLA_GEN ? 64 : 82; c->major = 8; c->minor = 6; c->totalGlobalMem = (size_t)24 << 30; return 0;
}
template <typename F> static int cudaFuncGetAttributes(cudaFuncAttributes *, F) { return 0; }
template <typename F> static int cudaFuncSetAttribute(F, int, int) { return 0; }
#if GLA_GEN
typedef cudaDeviceProp hipDeviceProp_t; typedef int hipError_t;
enum { hipSuccess = 0 };
#define hipGetDeviceCount cudaGetDeviceCount
#define hipGetDevice cudaGetDevice
#define hipGetDeviceProperties cudaGetDeviceProperties
#define hipGetErrorString cudaGetErrorString
#endif
