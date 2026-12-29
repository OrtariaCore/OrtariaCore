// A HIP runtime without a card: the real programs for Radeon run on it, and it writes which kernels they launch.
// Memory is memory, small copies are done, kernels do nothing, except those that give the choices of the router to the host:
// they make some up (Qwen4 and NemoChonk).  A graph does again what was launched while it was captured.  It proves which path a file takes through the program; it proves nothing about the values.
//   HIP_NONE_LOG=file   launches of each kernel, written at the end      HIP_NONE_MIB=n   memory of the card (24560)
//   HIP_NONE_TELL=n     says each allocation of n MiB or more
//   HIP_NONE_RAM=n      the program sees n MiB of free memory, and no limit of a control group
//   HIP_NONE_SIZES=file  "kernel bytes lanes" a line, from the notes of the code object: local memory it was compiled with, largest block.  What does not fit is refused, as by a card
//   HIP_NONE_GFX=1100   the card that is made up                         HIP_NONE_BIG=n   copies of more bytes are not done, but those to the host are (1 MiB)
//   HIP_NONE_FAIL=call:n  the n-th call of that name fails, once: hipStreamCreate, hipEventCreate, hipEventRecord, hipHostMalloc
//   HIP_NONE_ORDER=file  what is asked of the streams, in order: launches, copies, events recorded and waited for, waits of the processor
//   HIP_NONE_NARROW=1   local memory a launch chooses is refused above what the kernel was compiled with (hipFuncSetAttribute), like a runtime that is stricter
// g++ -O2 -std=c++17 -shared -fPIC -I/opt/rocm/include -o libamdhip64.so.7 tests/hip_none.cpp      (LD_PRELOAD it)
#define __HIP_PLATFORM_AMD__ 1
#include <hip/hip_runtime_api.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
namespace {
std::mutex lock;
std::map<const void *, std::string> &names() { static auto *m = new std::map<const void *, std::string>; return *m; }
std::map<std::string, long> &launched() { static auto *m = new std::map<std::string, long>; return *m; }
std::map<const char *, size_t> &held() { static auto *m = new std::map<const char *, size_t>; return *m; }
std::map<const void *, size_t> &pinned() { static auto *m = new std::map<const void *, size_t>; return *m; }
size_t used = 0, most = 0, host = 0, host_most = 0, own_most = 0; std::atomic<long> graphs{0}, waits{0}, copies{0}; std::atomic<unsigned long long> moved{0};
long number(const char *n, long other) { const char *v = getenv(n); return v && *v ? atol(v) : other; }
size_t card() { static const size_t n = (size_t)number("HIP_NONE_MIB", 24560) << 20; return n; }
size_t big() { static const size_t n = (size_t)number("HIP_NONE_BIG", 1 << 20); return n; }
void write_log() {
    const char *p = getenv("HIP_NONE_LOG"); if (!p) return;
    FILE *f = fopen(p, "w"); if (!f) return;
    std::lock_guard<std::mutex> g(lock);
    for (const auto &k : launched()) fprintf(f, "%ld\t%s\n", k.second, k.first.c_str());
    fprintf(f, "%zu\t(MiB of the card at the end)\n%zu\t(MiB of the card at most)\n%zu\t(MiB of the host at most)\n%zu\t(MiB of the host asked from the runtime)\n%ld\t(waits for the card)\n%ld\t(copies)\n%llu\t(bytes copied)\n%ld\t(graphs)\n", used >> 20, most >> 20, host_most >> 20, own_most >> 20, waits.load(), copies.load(), moved.load(), graphs.load());
    fclose(f);
}
thread_local hipError_t kept_error = hipSuccess;
hipError_t not_yet() { static std::atomic<int> n{0}; return ++n % 3 ? hipSuccess : (kept_error = hipErrorNotReady); }     // one query in three comes too early
// true for the call that HIP_NONE_FAIL names; the error stays until it is read
bool fails(const char *call) {
    static const char *const v = getenv("HIP_NONE_FAIL"); if (!v) return false;
    static std::atomic<long> n{0}; const char *const at = strchr(v, ':'); const size_t l = strlen(call);
    if (!at || (size_t)(at - v) != l || strncmp(v, call, l) || ++n != atol(at + 1)) return false;
    fprintf(stderr, "hip_none: %s fails, as asked\n", call); kept_error = hipErrorOutOfMemory; return true;
}
void tell(const char *what, const void *stream, const void *of = nullptr, const char *name = "") {
    static FILE *const f = [] { const char *p = getenv("HIP_NONE_ORDER"); return p ? fopen(p, "w") : (FILE *)nullptr; }();
    if (f) fprintf(f, "%s\t%p\t%p\t%s\n", what, stream, of, name);
}
struct size { long local, lanes; };
const size *size_of(const std::string &k) {
    static const auto *const m = [] {
        auto *t = new std::map<std::string, size>; const char *p = getenv("HIP_NONE_SIZES"); FILE *f = p ? fopen(p, "r") : nullptr;
        if (p && !f) { fprintf(stderr, "hip_none: no file %s\n", p); abort(); }
        char n[4096]; size s; while (f && fscanf(f, "%4095s %ld %ld", n, &s.local, &s.lanes) == 3) (*t)[n] = s;
        if (f) fclose(f);
        return t; }();
    const auto i = m->find(k); return i == m->end() ? nullptr : &i->second;
}
struct at_end { ~at_end() { write_log(); } } last;
hipError_t copy(void *to, const void *from, size_t n, hipMemcpyKind kind) { ++copies; moved += n; if (n <= big() || kind == hipMemcpyDeviceToHost) memmove(to, from, n); return hipSuccess; }
// a graph keeps what was launched while it was captured, and does it when it is launched itself
using todo = std::vector<std::function<void()>>;
struct lane { todo *kept = nullptr; };                      // a stream; not null: it is being captured
void now_or_later(hipStream_t s, std::function<void()> f) { lane *l = (lane *)s; if (l && l->kept) l->kept->push_back(std::move(f)); else f(); }
struct call { dim3 g, b; size_t dyn; hipStream_t s; }; thread_local call calls[8]; thread_local int depth = 0;
}
#define E extern "C" __attribute__((visibility("default")))
E hipError_t hipMalloc(void **p, size_t n) {
    std::lock_guard<std::mutex> g(lock);
    if (used + n > card()) { fprintf(stderr, "hip_none: %zu MiB asked, %zu of %zu taken\n", n >> 20, used >> 20, card() >> 20); *p = nullptr; return hipErrorOutOfMemory; }
    void *m = mmap(nullptr, n + 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);      // shared: apart from the memory of the program in /proc
    if (m == MAP_FAILED) return hipErrorOutOfMemory;
    held()[(char *)m] = n; used += n; if (used > most) most = used; *p = m;
    static const size_t tell = (size_t)number("HIP_NONE_TELL", 0) << 20;
    if (tell && n >= tell) fprintf(stderr, "hip_none: + %zu MiB, %zu taken\n", n >> 20, used >> 20);
    return hipSuccess;
}
E hipError_t hipFree(void *p) { std::lock_guard<std::mutex> g(lock); const auto i = held().find((char *)p); if (i != held().end()) { used -= i->second; munmap(p, i->second + 4096); held().erase(i); } return hipSuccess; }
E hipError_t hipMallocAsync(void **p, size_t n, hipStream_t) { return hipMalloc(p, n); }
E hipError_t hipMemGetInfo(size_t *f, size_t *all) { std::lock_guard<std::mutex> g(lock); if (f) *f = card() - used; if (all) *all = card(); return hipSuccess; }
// HIP_NONE_SAME=1: every 4 MiB of a large buffer of the host are the same 4 MiB, so that any size of card can be tried on a small machine
static hipError_t host_room(void **p, size_t n) {
    constexpr size_t part = 4u << 20;
    static const int same = number("HIP_NONE_SAME", 0) ? memfd_create("same", 0) : -1;
    if (same >= 0 && n > part) {
        static const bool sized = ftruncate(same, part) == 0; if (!sized) return hipErrorOutOfMemory;
        n = (n + 4096 + part - 1)/part*part;
        char *at = (char *)mmap(nullptr, n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        for (size_t i = 0; at != MAP_FAILED && i < n; i += part) if (mmap(at + i, part, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, same, 0) == MAP_FAILED) return hipErrorOutOfMemory;
        *p = at; return at == MAP_FAILED ? hipErrorOutOfMemory : hipSuccess;
    }
    *p = mmap(nullptr, n + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); return *p == MAP_FAILED ? hipErrorOutOfMemory : hipSuccess;
}
// memory of the host that the card reads, asked for or shown to the runtime: what is held at the same time
static void hold(const void *p, size_t n) { std::lock_guard<std::mutex> g(lock); size_t &at = pinned()[p]; host += n - at; at = n; if (host > host_most) host_most = host; }
static void let_go(const void *p) { std::lock_guard<std::mutex> g(lock); const auto at = pinned().find(p); if (at != pinned().end()) { host -= at->second; pinned().erase(at); } }
E hipError_t hipHostMalloc(void **p, size_t n, unsigned) {
    if (fails("hipHostMalloc")) { *p = nullptr; return hipErrorOutOfMemory; }
    const hipError_t e = host_room(p, n); if (e == hipSuccess) { hold(*p, n); std::lock_guard<std::mutex> g(lock); own_most += n; }
    return e;
}
E hipError_t hipMallocManaged(void **p, size_t n, unsigned) { return hipHostMalloc(p, n, 0); }
E hipError_t hipFreeHost(void *p) { let_go(p); return hipSuccess; }
E hipError_t hipHostRegister(void *p, size_t n, unsigned) { hold(p, n); return hipSuccess; }
E hipError_t hipHostUnregister(void *p) { let_go(p); return hipSuccess; }
E hipError_t hipHostGetDevicePointer(void **d, void *h, unsigned) { *d = h; return hipSuccess; }
E hipError_t hipMemcpy(void *to, const void *from, size_t n, hipMemcpyKind kind) { ++waits; return copy(to, from, n, kind); }
E hipError_t hipMemcpyAsync(void *to, const void *from, size_t n, hipMemcpyKind kind, hipStream_t s) { tell("copy", s, to); now_or_later(s, [=] { (void)copy(to, from, n, kind); }); return hipSuccess; }
E hipError_t hipMemcpy2DAsync(void *to, size_t dp, const void *from, size_t sp, size_t w, size_t h, hipMemcpyKind kind, hipStream_t s) { now_or_later(s, [=] { for (size_t i = 0; i < h; ++i) (void)copy((char *)to + i*dp, (const char *)from + i*sp, w, kind); }); return hipSuccess; }
E hipError_t hipMemcpyToSymbolAsync(const void *, const void *, size_t, size_t, hipMemcpyKind, hipStream_t) { return hipSuccess; }
E hipError_t hipMemcpyToSymbol(const void *, const void *, size_t, size_t, hipMemcpyKind) { return hipSuccess; }
E hipError_t hipMemcpyFromSymbol(void *to, const void *, size_t n, size_t, hipMemcpyKind) { memset(to, 0, n); return hipSuccess; }
E hipError_t hipMemset(void *p, int v, size_t n) { if (v || n <= big()) memset(p, v, n); return hipSuccess; }
E hipError_t hipMemsetAsync(void *p, int v, size_t n, hipStream_t s) { now_or_later(s, [=] { (void)hipMemset(p, v, n); }); return hipSuccess; }
E hipError_t hipDeviceSynchronize() { tell("sync all", nullptr); ++waits; return hipSuccess; }
E hipError_t hipGetDevice(int *d) { *d = 0; return hipSuccess; }
E hipError_t hipSetDevice(int) { return hipSuccess; }
E hipError_t hipGetDeviceCount(int *n) { *n = 1; return hipSuccess; }
E hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_tR0600 *p, int) {
    memset(p, 0, sizeof *p); const long gfx = number("HIP_NONE_GFX", 1100);
    snprintf(p->name, sizeof p->name, "a card made up by the test"); snprintf(p->gcnArchName, sizeof p->gcnArchName, "gfx%ld", gfx);
    p->totalGlobalMem = card(); p->major = (int)(gfx/100); p->minor = (int)(gfx/10%10); p->integrated = gfx == 1151; p->multiProcessorCount = 96; p->warpSize = 32; p->maxThreadsPerBlock = 1024; p->sharedMemPerBlockOptin = 65536;
    return hipSuccess;
}
E hipError_t hipDeviceGetAttribute(int *v, hipDeviceAttribute_t a, int) { *v = a == hipDeviceAttributePageableMemoryAccess || a == hipDeviceAttributeIntegrated ? 0 : 65536; return hipSuccess; }
E hipError_t hipDeviceGetStreamPriorityRange(int *a, int *b) { *a = 1; *b = -1; return hipSuccess; }
E const char *hipGetErrorString(hipError_t e) { return e == hipSuccess ? "no error" : e == hipErrorOutOfMemory ? "out of memory" : "made up by the test"; }
E hipError_t hipGetLastError() { const hipError_t e = kept_error; kept_error = hipSuccess; return e; }      // stays until it is read, as on a card
E hipError_t hipFuncSetAttribute(const void *f, hipFuncAttribute a, int v) {
    std::lock_guard<std::mutex> g(lock);
    const auto n = names().find(f); const size *const z = n == names().end() ? nullptr : size_of(n->second);
    static const bool narrow = number("HIP_NONE_NARROW", 0) != 0;
    if (a != hipFuncAttributeMaxDynamicSharedMemorySize || !(narrow && n != names().end() && v > 32768) && (!z || v + z->local <= 65536)) return hipSuccess;
    fprintf(stderr, "hip_none: %s may not have %d bytes of local memory beside its %ld\n", n->second.c_str(), v, z ? z->local : 0); return kept_error = hipErrorInvalidValue;
}
E hipError_t hipStreamCreate(hipStream_t *s) { if (fails("hipStreamCreate")) return hipErrorOutOfMemory; *s = (hipStream_t)new lane; return hipSuccess; }
E hipError_t hipStreamCreateWithFlags(hipStream_t *s, unsigned) { return hipStreamCreate(s); }
E hipError_t hipStreamCreateWithPriority(hipStream_t *s, unsigned, int) { return hipStreamCreate(s); }
E hipError_t hipStreamDestroy(hipStream_t) { return hipSuccess; }
E hipError_t hipStreamSynchronize(hipStream_t s) { tell("sync", s); ++waits; return hipSuccess; }
E hipError_t hipStreamQuery(hipStream_t) { return not_yet(); }
E hipError_t hipStreamWaitEvent(hipStream_t s, hipEvent_t e, unsigned) { tell("wait", s, e); return hipSuccess; }
E hipError_t hipStreamBeginCapture(hipStream_t s, hipStreamCaptureMode) { ((lane *)s)->kept = new todo; return hipSuccess; }
E hipError_t hipStreamEndCapture(hipStream_t s, hipGraph_t *g) { lane *l = (lane *)s; *g = (hipGraph_t)l->kept; l->kept = nullptr; return hipSuccess; }
E hipError_t hipStreamIsCapturing(hipStream_t s, hipStreamCaptureStatus *c) { *c = s && ((lane *)s)->kept ? hipStreamCaptureStatusActive : hipStreamCaptureStatusNone; return hipSuccess; }
E hipError_t hipGraphInstantiate(hipGraphExec_t *e, hipGraph_t g, hipGraphNode_t *, char *, size_t) { *e = (hipGraphExec_t)new todo(*(todo *)g); return hipSuccess; }
E hipError_t hipGraphLaunch(hipGraphExec_t e, hipStream_t) { ++graphs; for (const auto &f : *(todo *)e) f(); return hipSuccess; }
E hipError_t hipGraphDestroy(hipGraph_t g) { delete (todo *)g; return hipSuccess; }
E hipError_t hipGraphExecDestroy(hipGraphExec_t e) { delete (todo *)e; return hipSuccess; }
E hipError_t hipEventCreate(hipEvent_t *e) { if (fails("hipEventCreate")) return hipErrorOutOfMemory; *e = (hipEvent_t)new int(0); return hipSuccess; }
E hipError_t hipEventCreateWithFlags(hipEvent_t *e, unsigned) { return hipEventCreate(e); }
E hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
E hipError_t hipEventRecord(hipEvent_t e, hipStream_t s) { if (fails("hipEventRecord")) return hipErrorOutOfMemory; tell("record", s, e); return hipSuccess; }
E hipError_t hipEventQuery(hipEvent_t) { return not_yet(); }
E hipError_t hipEventSynchronize(hipEvent_t) { ++waits; return hipSuccess; }
E hipError_t hipEventElapsedTime(float *ms, hipEvent_t, hipEvent_t) { *ms = 1; return hipSuccess; }
E void **__hipRegisterFatBinary(const void *) { return (void **)new int(0); }
E void __hipUnregisterFatBinary(void **) {}
E void __hipRegisterVar(void **, void *, char *, char *, int, size_t, int, int) {}
E void __hipRegisterFunction(void **, const void *host, char *, const char *name, unsigned, void *, void *, void *, void *, int *) { std::lock_guard<std::mutex> g(lock); names()[host] = name; }
E hipError_t __hipPushCallConfiguration(dim3 g, dim3 b, size_t dyn, hipStream_t s) { calls[depth++ & 7] = {g, b, dyn, s}; return hipSuccess; }
E hipError_t __hipPopCallConfiguration(dim3 *g, dim3 *b, size_t *dyn, hipStream_t *s) { const call &c = calls[--depth & 7]; *g = c.g; *b = c.b; *dyn = c.dyn; *s = c.s; return hipSuccess; }
E hipError_t hipLaunchKernel(const void *f, dim3 grid, dim3 block, void **args, size_t dyn, hipStream_t s) {
    static unsigned any = 1;
    std::lock_guard<std::mutex> g(lock);
    const auto n = names().find(f);
    if (n == names().end()) { fprintf(stderr, "hip_none: a kernel nobody registered\n"); return hipErrorInvalidDeviceFunction; }
    // what the hardware refuses
    const unsigned lanes = block.x*block.y*block.z;
    if (!grid.x || !grid.y || !grid.z || !lanes || lanes > 1024) { fprintf(stderr, "hip_none: %s launched on %ux%ux%u of %u\n", n->second.c_str(), grid.x, grid.y, grid.z, lanes); return hipErrorInvalidConfiguration; }
    if (const size *const z = size_of(n->second)) if ((long)dyn + z->local > 65536 || (long)lanes > z->lanes) {
        fprintf(stderr, "hip_none: %s launched with %zu + %ld bytes of local memory, blocks of %u for %ld at most\n", n->second.c_str(), dyn, z->local, lanes, z->lanes); return kept_error = hipErrorInvalidValue; }
    ++launched()[n->second]; tell("launch", s, nullptr, n->second.c_str());
    if (n->second.find("2qxL4tell") != std::string::npos) {          // tell(sel, host, flag, count, n): 8 different experts a token
        int *host = *(int **)args[1], *flag = *(int **)args[2], *count = *(int **)args[3]; const int k = *(int *)args[4];
        now_or_later(s, [=] {
            for (int i = 0; i < k; ++i) { any = any*1664525 + 1013904223; host[i] = (int)((any >> 16)%32)*8 + i%8; }
            __atomic_store_n(flag, ++*count, __ATOMIC_RELEASE);
        });
    }
    if (n->second.find("25moe_router_warp512_kernel") != std::string::npos) {      // the same choice for the tokens of a prompt: (idx, weights, logits, bias, T, experts, K, ...)
        int *idx = *(int **)args[0]; const unsigned T = *(unsigned *)args[4], all = *(unsigned *)args[5], K = *(unsigned *)args[6];
        now_or_later(s, [=] { for (unsigned i = 0; i < T*K; ++i) { any = any*1664525 + 1013904223; idx[i] = (int)((any >> 16)%(all/K)*K + i%K); } });
    }
    if (n->second.find("4m5iqL5order") != std::string::npos) {       // order(route, T, blocks, ...): the experts of NemoChonk, K different ones a token
        struct route { const float *bias, *logits; float *w; int *idx, *count, *host; int K; } r; memcpy(&r, args[0], sizeof r); const int T = *(int *)args[1], blocks = *(int *)args[2];
        if (blocks) now_or_later(s, [=] {
            for (int i = 0; i < T*r.K; ++i) { any = any*1664525 + 1013904223; r.host[1 + i] = (int)((any >> 16)%(512/r.K))*r.K + i%r.K; }
            __atomic_store_n(r.host, 1, __ATOMIC_RELEASE);
        });
    }
    return hipSuccess;
}
E hipError_t hipInit(unsigned) { return hipSuccess; }
E hipError_t hipRuntimeGetVersion(int *v) { *v = 0; return hipSuccess; }
E hipError_t hipHostFree(void *p) { let_go(p); return hipSuccess; }
// The products of hipBLAS, which wants a real card to start: LD_PRELOAD this library for them to be found here first.
static int blas(const char *name) { std::lock_guard<std::mutex> g(lock); ++launched()[name]; return 0; }
E int hipblasCreate(void **h) { *h = new int(0); return 0; }
E int hipblasDestroy(void *) { return 0; }
E int hipblasSetStream(void *, void *) { return 0; }
E int hipblasSetMathMode(void *, int) { return 0; }
E int hipblasSgemm(...) { return blas("hipblasSgemm"); }
E int hipblasSgemmStridedBatched(...) { return blas("hipblasSgemmStridedBatched"); }
E int hipblasGemmEx(...) { return blas("hipblasGemmEx"); }
E int hipblasGemmStridedBatchedEx(...) { return blas("hipblasGemmStridedBatchedEx"); }

// what the program reads to count its memory
extern "C" __attribute__((visibility("default"))) FILE *fopen(const char *name, const char *mode) {
    static FILE *(*const real)(const char *, const char *) = (FILE *(*)(const char *, const char *))dlsym(RTLD_NEXT, "fopen");
    if (const char *mib = getenv("HIP_NONE_RAM")) {
        const std::string n = name; char text[64]; int len = 0;
        if (n == "/proc/meminfo") len = snprintf(text, sizeof text, "MemAvailable: %lld kB\n", atoll(mib) << 10);
        else if (n.size() > 11 && n.compare(n.size() - 11, 11, "/memory.max") == 0) len = snprintf(text, sizeof text, "max\n");
        if (len) { FILE *f = tmpfile(); if (f) { fwrite(text, 1, (size_t)len, f); rewind(f); } return f; }
    }
    return real(name, mode);
}
