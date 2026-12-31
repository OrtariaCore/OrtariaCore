// A CUDA runtime without a card, for tests/test_qwen4_moves.cu: memory is memory, copies are done at once, kernels do nothing.
// stub_fail: the copy of that rank from now on is not done; the error comes from the call itself, or (stub_late) from the next wait.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <sys/mman.h>
typedef int err;
enum { OK = 0, NO_MEMORY = 2, UNKNOWN = 999 };
size_t stub_card = 0; long stub_copies = 0, stub_fail = 0; bool stub_late = false;
static bool pending = false; static std::map<void *, size_t> held; static size_t used = 0; static std::mutex lock;
static err waited() { if (!pending) return OK; pending = false; return UNKNOWN; }
static err copy(void *to, const void *from, size_t n) {
    ++stub_copies;
    if (stub_fail && --stub_fail == 0) { if (!stub_late) return UNKNOWN; pending = true; return OK; }
    memmove(to, from, n); return OK;
}
#ifdef DS4_WIN_CARD
#include <cstdio>
#include <vector>
size_t stub_pin = (size_t)150 << 20; long stub_refused = 0; static uint64_t pins = 0; static std::vector<char *> ends;
static void crosses(const void *p, size_t n) { for (char *e : ends) if ((char *)p < e && e < (char *)p + n) { fprintf(stderr, "a copy crosses the end of what is pinned\n"); puts("FAILED: a copy crosses the end of what is pinned"); fflush(stdout); _Exit(2); } }
#else
static void crosses(const void *, size_t) {}
#endif
extern "C" {
err cudaMalloc(void **p, size_t n) { std::lock_guard<std::mutex> g(lock); if (used + n > stub_card) return NO_MEMORY; *p = mmap(0, n + 1, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); held[*p] = n; used += n; return OK; }
err cudaFree(void *p) { std::lock_guard<std::mutex> g(lock); const auto i = held.find(p); if (i != held.end()) { used -= i->second; munmap(p, i->second + 1); held.erase(i); } return OK; }
err cudaMemGetInfo(size_t *f, size_t *all) { *f = stub_card - used; *all = stub_card; return OK; }
err cudaHostAlloc(void **p, size_t n, unsigned) { *p = calloc(1, n + 64); return OK; }
err cudaFreeHost(void *p) { free(p); return OK; }
#ifdef DS4_WIN_CARD                      // os/windows/ds4_win_gpu.h: a driver that takes less than what is allowed
err cudaHostRegister(void *p, size_t n, unsigned) { if (n > stub_pin) { ++stub_refused; return NO_MEMORY; } ends.push_back((char *)p + n); return OK; }
err cudaHostUnregister(void *p) { return OK; }
err cudaStreamQuery(void *) { return OK; }
uint64_t ds4_win_pin_take(uint64_t n) { const uint64_t limit = (uint64_t)200 << 20, left = limit - pins; if (n > left) n = left; pins += n; return n; }
void ds4_win_pin_give(uint64_t n) { pins -= n; }
uint64_t ds4_win_pin_used(void) { return pins; }
void *ds4_win_pages(uint64_t n) { return malloc(n); }
void ds4_win_pages_free(void *p) { free(p); }
#else
err cudaHostRegister(void *, size_t, unsigned) { return OK; }
err cudaHostUnregister(void *) { return OK; }
#endif
err cudaMemcpy(void *to, const void *from, size_t n, int) { memcpy(to, from, n); return OK; }
err cudaMemcpyAsync(void *to, const void *from, size_t n, int, void *) { crosses(to, n); crosses(from, n); return copy(to, from, n); }
err cudaMemset(void *p, int v, size_t n) { memset(p, v, n); return OK; }
err cudaMemsetAsync(void *p, int v, size_t n, void *) { if (!v && n >= (64u << 20) && !madvise(p, n, MADV_DONTNEED)) return OK; memset(p, v, n); return OK; }      // zeros without taking the memory
err cudaEventCreateWithFlags(void **e, unsigned) { static char any; *e = &any; return OK; }
err cudaEventRecord(void *, void *) { return OK; }
err cudaEventQuery(void *) { return waited(); }
err cudaEventSynchronize(void *) { return waited(); }
err cudaStreamCreateWithFlags(void **s, unsigned) { static char any; *s = &any; return OK; }
err cudaStreamSynchronize(void *) { return waited(); }
err cudaStreamWaitEvent(void *, void *, unsigned) { return OK; }
err cudaDeviceSynchronize() { return waited(); }
err cudaGetLastError() { return OK; }
const char *cudaGetErrorString(err) { return "made up by the test"; }
err cudaGetDevice(int *d) { *d = 0; return OK; }
err cudaGetDeviceCount(int *n) { *n = 1; return OK; }
err cudaGetDeviceProperties(void *p, int) { memset(p, 0, 256); strcpy((char *)p, "no card"); return OK; }      // the name comes first
err cudaFuncGetAttributes(void *, const void *) { return OK; }
err cudaStreamDestroy(void *) { return OK; }
err cudaStreamBeginCapture(void *, int) { return UNKNOWN; }
err cudaStreamEndCapture(void *, void **) { return UNKNOWN; }
err cudaGraphInstantiate(...) { return UNKNOWN; }
err cudaGraphLaunch(void *, void *) { return UNKNOWN; }
err cudaGraphDestroy(void *) { return OK; }
err cudaGraphExecDestroy(void *) { return OK; }
err cudaSetDevice(int) { return OK; }
err cudaDeviceGetAttribute(int *v, int, int) { *v = 82; return OK; }
err cudaFuncSetAttribute(const void *, int, int) { return OK; }
err __cudaPushCallConfiguration(...) { return OK; }
err __cudaPopCallConfiguration(...) { return OK; }
err __cudaGetKernel(void **k, const void *) { static char any; *k = &any; return OK; }
err __cudaLaunchKernel(...) { return OK; }
err cudaLaunchKernel(...) { return OK; }
void **__cudaRegisterFatBinary(void *) { static void *h; return &h; }
void __cudaRegisterFatBinaryEnd(void **) {}
void __cudaUnregisterFatBinary(void **) {}
void __cudaRegisterFunction(...) {}
void __cudaRegisterVar(...) {}
}
