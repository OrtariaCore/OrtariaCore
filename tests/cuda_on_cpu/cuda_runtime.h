// The part of CUDA that the kernels of cuda/glimmer use, on the processor: a block at a time, a stack for each of its threads.
// For tests of the arithmetic and of the barriers without a card (tests/test_glimmer_kernels.py).  Slow, one thread.
#define __CUDA_ON_CPU__ 1
#pragma once
#include <algorithm>
#include <cmath>
#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ucontext.h>
#include <vector>
using std::min; using std::max;
#define __device__
#define __host__
#define __global__
#define __shared__
#define __constant__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __align__(n) __attribute__((aligned(n)))
#define __restrict__
struct uint2 { uint32_t x, y; }; struct alignas(16) uint4 { uint32_t x, y, z, w; }; struct int2 { int x, y; }; struct alignas(16) int4 { int x, y, z, w; };
struct float2 { float x, y; }; struct alignas(16) float4 { float x, y, z, w; }; struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
static inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return {a, b, c, d}; }
static inline uint2 make_uint2(uint32_t a, uint32_t b) { return {a, b}; }
static inline int2 make_int2(int a, int b) { return {a, b}; }
static inline int4 make_int4(int a, int b, int c, int d) { return {a, b, c, d}; }
static inline float2 make_float2(float a, float b) { return {a, b}; }
static inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }

// ---- the threads of a block --------------------------------------------------------------------
struct shim_gate { int in = 0, live = 0; unsigned turn = 0; };
struct shim_thread { ucontext_t first; jmp_buf at; bool begun, done; };
static struct { int n, now; void (*body)(void *); void *arg; std::vector<shim_thread> t; std::vector<char> stacks; jmp_buf home; shim_gate block, warp[32]; } shim;
static dim3 blockIdx, blockDim;
struct shim_tid { struct { operator int() const { return shim.now; } } x; } static threadIdx;
#define SHIM_STACK (256 << 10)
static void shim_next() {                       // the next thread that is not done
    for (int i = 1; i <= shim.n; ++i) {
        const int k = (shim.now + i) % shim.n;
        shim_thread &t = shim.t[k];
        if (t.done) continue;
        shim.now = k;
        if (t.begun) _longjmp(t.at, 1);
        t.begun = true; setcontext(&t.first);
    }
    _longjmp(shim.home, 1);
}
static void shim_yield() { if (!_setjmp(shim.t[shim.now].at)) shim_next(); }
static bool shim_last(shim_gate &g) { if (g.in < g.live || !g.live) return false; g.in = 0; ++g.turn; return true; }
template <typename F> static void shim_wait(shim_gate &g, F last) {
    const unsigned turn = g.turn;
    if (++g.in == g.live) { last(); shim_last(g); return; }
    for (long spins = 0; g.turn == turn; shim_yield()) if (++spins > 100000000) { puts("FAIL: a barrier that some threads never reach"); exit(1); }
}
static void shim_start() {
    shim.body(shim.arg);
    shim.t[shim.now].done = true;
    shim_gate &w = shim.warp[shim.now >> 5];
    --w.live; if (w.in) { puts("FAIL: a lane left while its warp waits"); exit(1); }
    --shim.block.live; shim_last(shim.block);
    shim_next();
}
template <typename F> static void shim_launch(int blocks, int threads, F f) {
    shim.n = threads; shim.t.resize(threads); shim.stacks.resize((size_t)threads*SHIM_STACK); blockDim = dim3(threads);
    shim.body = [](void *p) { (*(F *)p)(); }; shim.arg = &f;
    for (int b = 0; b < blocks; ++b) {
        blockIdx = dim3(b, 0, 0);
        shim.block = shim_gate(); shim.block.live = threads;
        for (int i = 0; i < threads; ++i) {
            shim_thread &t = shim.t[i];
            if (!(i & 31)) shim.warp[i >> 5] = shim_gate();
            ++shim.warp[i >> 5].live;
            t.begun = t.done = false;
            getcontext(&t.first); t.first.uc_stack.ss_sp = &shim.stacks[(size_t)i*SHIM_STACK]; t.first.uc_stack.ss_size = SHIM_STACK; t.first.uc_link = nullptr;
            makecontext(&t.first, shim_start, 0);
        }
        shim.now = threads - 1;
        if (!_setjmp(shim.home)) shim_next();
    }
}
static void __syncthreads() { shim_wait(shim.block, [] {}); }
static shim_gate &shim_warp() { return shim.warp[shim.now >> 5]; }
static void __syncwarp() { shim_wait(shim_warp(), [] {}); }
static void __threadfence() {}
static float shim_f[32][32], shim_o[32][32];
static float __shfl_xor_sync(uint32_t, float v, int o) {
    const int w = shim.now >> 5, l = shim.now & 31;
    shim_f[w][l] = v; shim_wait(shim_warp(), [&] { memcpy(shim_o[w], shim_f[w], sizeof shim_o[w]); }); const float r = shim_o[w][l ^ o]; __syncwarp(); return r;
}
static inline int atomicAdd(int *p, int v) { const int o = *p; *p += v; return o; }
static inline uint32_t __funnelshift_rc(uint32_t lo, uint32_t hi, uint32_t n) { return n >= 32 ? hi : (uint32_t)(((uint64_t)hi << 32 | lo) >> n); }
static inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) { const uint64_t v = (uint64_t)b << 32 | a; uint32_t r = 0; for (int i = 0; i < 4; ++i) r |= (uint32_t)((v >> 8*((s >> 4*i) & 7)) & 255) << 8*i; return r; }
static inline float __int_as_float(int v) { float f; memcpy(&f, &v, 4); return f; }
static inline float __uint_as_float(uint32_t v) { float f; memcpy(&f, &v, 4); return f; }
static inline uint32_t __cvta_generic_to_shared(const void *p);
extern __align__(64) char smem[];
static inline uint32_t __cvta_generic_to_shared(const void *p) { return (uint32_t)((const char *)p - smem); }
static inline int __popc(uint32_t v) { return __builtin_popcount(v); }

// ---- the products of the tensor cores ------------------------------------------------------------
struct shim_mma { uint32_t a[4], b[2]; int c[4]; };
static shim_mma shim_m[32][32];
static void shim_product(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    const int w = shim.now >> 5, l = shim.now & 31;
    shim_mma *const m = shim_m[w];
    m[l] = {{a0, a1, a2, a3}, {b0, b1}, {c[0], c[1], c[2], c[3]}};
    shim_wait(shim_warp(), [&] {
        int8_t A[16][32], B[8][32];
        for (int i = 0; i < 32; ++i) for (int k = 0; k < 4; ++k) {
            const int g = i >> 2, t = i & 3;
            A[g][4*t + k] = (int8_t)(m[i].a[0] >> 8*k); A[g + 8][4*t + k] = (int8_t)(m[i].a[1] >> 8*k); A[g][16 + 4*t + k] = (int8_t)(m[i].a[2] >> 8*k); A[g + 8][16 + 4*t + k] = (int8_t)(m[i].a[3] >> 8*k);
            B[g][4*t + k] = (int8_t)(m[i].b[0] >> 8*k); B[g][16 + 4*t + k] = (int8_t)(m[i].b[1] >> 8*k);
        }
        for (int i = 0; i < 32; ++i) for (int j = 0; j < 4; ++j) {
            int s = 0; for (int k = 0; k < 32; ++k) s += A[(i >> 2) + 8*(j >> 1)][k]*B[2*(i & 3) + (j & 1)][k];
            m[i].c[j] += s;
        }
    });
    memcpy(c, m[l].c, sizeof c);
    __syncwarp();                               // everyone has read
}
static void shim_copy16(uint32_t dst, const void *src) { memcpy(smem + dst, src, 16); }
