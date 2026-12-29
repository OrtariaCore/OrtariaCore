// The experts of Qwen4 from the records of pack.h: 512 gates and 512 rows of 2048, SwiGLU, 2048 rows of 512.
//
// A block of the first product owns 32 rows of the gates and of the up matrix, its 8 warps a record of each; the results
// are multiplied, turned into int8 with one scale for 32 values, and the second product reads them.  The work done for a
// token is the same whatever the number of tokens served together: a draft that is checked gives the bits of plain decoding.
// Fusing the activation with the quantization for the next product follows Strata (MIT, Copyright (c) 2026 Niko1221 and
// the Strata contributors), see licenses/.
#pragma once
#include "../mistral5/iq.cuh"
#include "../mistral5/iq_batch.cuh"
#include "qx.h"

namespace qx {
using namespace m5iq;

struct xjob { const char *w; int cnt, first; };             // an expert: gates, up, down one after the other; its pairs
struct xjobs { int n, pad[3]; xjob j[QX_ROWS*QX_USED + 1]; int col[QX_ROWS*QX_SLOTS]; };   // a pair: token*9 + rank, rank 8 is the shared expert, always job 0

static __device__ constexpr int glu_bytes(int t) { return QX_FF*(QX_WIDTH/256)*m5r_bytes_dev(t); }   // of the gates, and of the up matrix

// Resident experts: the jobs of a layer straight from the choices of the router.
static __global__ void list_jobs(const int *__restrict__ sel, const char *const *__restrict__ tab, xjobs *__restrict__ J, int T) {
    __shared__ int id[QX_ROWS*QX_USED], lead[QX_ROWS*QX_USED];
    const int i = threadIdx.x, n = T*QX_USED;
    if (i < n) id[i] = sel[i];
    __syncthreads();
    int first = i, count = 0, before = 0;
    if (i < n) {
        for (int k = n - 1; k >= 0; --k) if (id[k] == id[i]) { first = k; ++count; before += k < i; }
        lead[i] = first;
    }
    __syncthreads();
    if (i < n) {
        int job = 1, at = T;                                 // leaders before mine, and their pairs
        for (int k = 0; k < n; ++k) { job += lead[k] == k && k < first; at += lead[k] < first; }
        J->col[at + before] = (i/QX_USED)*QX_SLOTS + i%QX_USED;
        if (first == i) J->j[job] = {tab[id[i]], count, at};
    }
    if (i < T) J->col[i] = i*QX_SLOTS + QX_USED;
    if (i == 0) {
        int leaders = 0;
        for (int k = 0; k < n; ++k) leaders += lead[k] == k;
        J->j[0] = {tab[QX_EXPERTS], T, 0};
        J->n = leaders + 1;
    }
}

template <int NC> static __device__ __forceinline__ void bring(uint8_t *near, const int8_t *q, const float2 *s, const int (&row)[NC], int cols, cols_t (&c)[NC]) {
    int8_t *const nq = (int8_t *)near; float2 *const ns = (float2 *)(near + NC*cols);
#pragma unroll
    for (int k = 0; k < NC; ++k) {
        const uint4 *const a = (const uint4 *)(q + (int64_t)row[k]*cols), *const b = (const uint4 *)(s + (int64_t)row[k]*(cols/32));
#ifdef __HIP_PLATFORM_AMD__
        const int step = blockDim.x;                        // 64, 128 or 256
#else
        enum { step = 256 };
#endif
        for (int i = threadIdx.x; i < cols/16; i += step) ((uint4 *)(nq + k*cols))[i] = a[i];
        for (int i = threadIdx.x; i < cols/64; i += step) ((uint4 *)(ns + k*(cols/32)))[i] = b[i];
        c[k] = {nq + k*cols, ns + k*(cols/32)};
    }
}

// 32 gated values of a pair, a lane each, in int8.  i: the first one
static __device__ __forceinline__ void gated8(float v, float w, int64_t i, int8_t *__restrict__ h, float2 *__restrict__ hs) { put1(silu(v)*w, i + (threadIdx.x & 31), h, hs); }
// q, s: activations of the tokens.  h, hs: [pair][512] and its scales.
template <int TY, int NC>
static __device__ __forceinline__ void glu_rows(const xjob &j, const int *col, int at, int tile, const int8_t *q, const float2 *s, uint8_t *smem, int8_t *__restrict__ h, float2 *__restrict__ hs) {
    constexpr int RB = 32*m5r_bytes_dev(TY), L = tr<TY>::LUT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const char *const g = j.w + (int64_t)tile*8*RB + warp*RB, *const u = g + glu_bytes(TY);
    int p[NC], row[NC]; cols_t c[NC];
    ahead<RB> x;
    ask<RB>(x, g, lane);
    pairs<NC>(col, j.cnt, at, p);
#pragma unroll
    for (int k = 0; k < NC; ++k) row[k] = p[k]/QX_SLOTS;
    bring<NC>(smem + L, q, s, row, QX_WIDTH, c);
    __syncthreads();
    asked<RB>(x);
    float a[NC], b[NC];
#pragma unroll
    for (int k = 0; k < NC; ++k) a[k] = b[k] = 0.0f;
    {
        rec_t<TY> R;
        fetch<TY>(R, g, lane);
        mul<TY, NC>(a, R, c, warp, smem, [&]() { ask<RB>(x, u, lane); });
        asked<RB>(x);
        fetch<TY>(R, u, lane);
        mul<TY, NC>(b, R, c, warp, smem);
    }
    __syncthreads();                                         // the activations are no longer needed: their place holds the sums
    float *const f = (float *)(smem + L);
#pragma unroll
    for (int k = 0; k < NC; ++k) { f[(k*16 + warp)*32 + lane] = a[k]; f[(k*16 + 8 + warp)*32 + lane] = b[k]; }
    __syncthreads();
    if (warp < NC && at + warp < j.cnt) {
        float v = f[(warp*16)*32 + lane], w = f[(warp*16 + 8)*32 + lane];
#pragma unroll
        for (int i = 1; i < 8; ++i) { v += f[(warp*16 + i)*32 + lane]; w += f[(warp*16 + 8 + i)*32 + lane]; }
        gated8(v, w, (int64_t)col[at + warp]*QX_FF + tile*32, h, hs);
    }
}
// One token of the shared expert, whose records are twice as long as the others': a block for the gates, another for the up
// matrix.  The last one to end multiplies.  The bits are those of glu_rows.  sums: [tile][2][32], count: [tile], left at 0.
static __device__ __forceinline__ void glu_half(const xjob &j, int pair, int tile, int half, const int8_t *q, const float2 *s, uint8_t *smem, float *__restrict__ sums, int *__restrict__ count, int8_t *__restrict__ h, float2 *__restrict__ hs) {
    constexpr int RB = 32*m5r_bytes_dev(M5R_Q8_0);
    __shared__ int before;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row[1] = {pair/QX_SLOTS};
    const char *const w = j.w + (int64_t)tile*8*RB + warp*RB + half*glu_bytes(M5R_Q8_0);
    ahead<RB> x; cols_t c[1]; float a[1] = {0.0f};
    ask<RB>(x, w, lane);
    bring<1>(smem, q, s, row, QX_WIDTH, c);
    __syncthreads();
    asked<RB>(x);
    rec_t<M5R_Q8_0> R;
    fetch<M5R_Q8_0>(R, w, lane);
    mul<M5R_Q8_0, 1>(a, R, c, warp, smem);
    __syncthreads();                                         // the activations are no longer needed
    float *const f = (float *)smem, *const mine = sums + tile*64;
    f[threadIdx.x] = a[0];
    __syncthreads();
    if (!warp) {
        float v = f[lane];
#pragma unroll
        for (int i = 1; i < 8; ++i) v += f[i*32 + lane];
        mine[half*32 + lane] = v;
    }
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) { before = atomicAdd(count + tile, 1); __threadfence(); }
    __syncthreads();
    if (before != 1 || warp) return;
    if (!lane) count[tile] = 0;
    __threadfence();
    const volatile float *const z = mine + lane;
    gated8(z[0], z[32], (int64_t)pair*QX_FF + tile*32, h, hs);
}
template <int TY, int NC>
static __device__ __forceinline__ void glu_job(const xjob &j, const int *col, int tile, const int8_t *q, const float2 *s, uint8_t *smem, int8_t *__restrict__ h, float2 *__restrict__ hs) {
    fill<TY>(smem, threadIdx.x, 256);
    for (int at = 0; at < j.cnt;) {
        const int left = j.cnt - at;
        if (at) __syncthreads();
        if (left == 1 || NC == 1) { glu_rows<TY, 1>(j, col, at, tile, q, s, smem, h, hs); at += 1; }
        else if (left == 2 || NC == 2) { if constexpr (NC >= 2) glu_rows<TY, 2>(j, col, at, tile, q, s, smem, h, hs); at += 2; }
        else { if constexpr (NC == 4) glu_rows<TY, 4>(j, col, at, tile, q, s, smem, h, hs); at += 4; }
    }
}
#ifndef __HIP_PLATFORM_AMD__                                // Radeon: rocm/qx_amd.cuh
#define QX_NEAR(NC, cols) ((NC)*((cols) + (cols)/4) > (NC)*2048 ? (NC)*((cols) + (cols)/4) : (NC)*2048)
// VAL: the jobs come with the launch, else from the card.  shared: job 0 is the shared expert, in Q8_0; 2: of one token, by
// halves, the second one after the last job.
template <int TY, int NC, bool VAL>
static __global__ void __launch_bounds__(256, 2) glu(const xjobs val, const xjobs *__restrict__ dev, int shared, const int8_t *__restrict__ q, const float2 *__restrict__ s, int8_t *__restrict__ h, float2 *__restrict__ hs, float *__restrict__ sums, int *__restrict__ count) {
    __shared__ __align__(16) uint8_t smem[tr<TY>::LUT + QX_NEAR(NC, QX_WIDTH)];
    const int y = blockIdx.y, n = VAL ? val.n : dev->n;
    if constexpr (NC == 1) if (shared == 2 && (y == 0 || y == n)) {
        const xjob j = VAL ? val.j[0] : dev->j[0];
        glu_half(j, VAL ? val.col[j.first] : dev->col[j.first], blockIdx.x, y != 0, q, s, smem, sums, count, h, hs);
        return;
    }
    if (y >= n) return;
    const xjob j = VAL ? val.j[y] : dev->j[y];
    __shared__ int col[QX_ROWS + 1];
    if (threadIdx.x < j.cnt) col[threadIdx.x] = VAL ? val.col[j.first + threadIdx.x] : dev->col[j.first + threadIdx.x];
    __syncthreads();
    if (shared && y == 0) glu_job<M5R_Q8_0, NC>(j, col, blockIdx.x, q, s, smem, h, hs);
    else glu_job<TY, NC>(j, col, blockIdx.x, q, s, smem, h, hs);
}

#endif

// The way back: 4 tiles of 32 rows a block, two warps each.
template <int TY, int NC>
static __device__ __forceinline__ void down_job(const xjob &j, int64_t skip, const int *col, const int8_t *__restrict__ h, const float2 *__restrict__ hs, uint8_t *smem, float *f, float *__restrict__ out) {
    constexpr int RB = 32*m5r_bytes_dev(TY), L = tr<TY>::LUT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tile = blockIdx.x*4 + (warp >> 1);
    const char *const w = j.w + skip + (int64_t)tile*2*RB + (warp & 1)*RB;
    ahead<RB> x;
    ask<RB>(x, w, lane);
    fill<TY>(smem, threadIdx.x, 256);
    const auto run = [&](auto width, int at) {
        constexpr int N = decltype(width)::value;
        int p[N]; cols_t c[N]; float acc[N];
        pairs<N>(col, j.cnt, at, p);
        bring<N>(smem + L, h, hs, p, QX_FF, c);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < N; ++k) acc[k] = 0.0f;
        rec_t<TY> R;
        fetch<TY>(R, w, lane);
        mul<TY, N>(acc, R, c, warp & 1, smem);
#pragma unroll
        for (int k = 0; k < N; ++k) f[(k*8 + warp)*32 + lane] = acc[k];
        __syncthreads();
        if (!(warp & 1))
#pragma unroll
            for (int k = 0; k < N; ++k) if (at + k < j.cnt) out[(int64_t)p[k]*QX_WIDTH + tile*32 + lane] = acc[k] + f[(k*8 + warp + 1)*32 + lane];
    };
    for (int at = 0; at < j.cnt;) {
        const int left = j.cnt - at;
        if (at) __syncthreads();
        if (left == 1 || NC == 1) { run(std::integral_constant<int, 1>(), at); at += 1; }
        else if (left == 2 || NC == 2) { if constexpr (NC >= 2) run(std::integral_constant<int, 2>(), at); at += 2; }
        else { if constexpr (NC == 4) run(std::integral_constant<int, 4>(), at); at += 4; }
    }
    asked<RB>(x);
}
template <int TY, int NC, bool VAL>
static __global__ void __launch_bounds__(256, 2) down(const xjobs val, const xjobs *__restrict__ dev, int shared, int64_t skip, const int8_t *__restrict__ h, const float2 *__restrict__ hs, float *__restrict__ out) {
    __shared__ __align__(16) uint8_t smem[tr<TY>::LUT + NC*(QX_FF + QX_FF/4)];
    __shared__ float f[NC*8*32];
    const int y = blockIdx.y;
    if (y >= (VAL ? val.n : dev->n)) return;
    const xjob j = VAL ? val.j[y] : dev->j[y];
    __shared__ int col[QX_ROWS + 1];
    if (threadIdx.x < j.cnt) col[threadIdx.x] = VAL ? val.col[j.first + threadIdx.x] : dev->col[j.first + threadIdx.x];
    __syncthreads();
    if (shared && y == 0) down_job<M5R_Q8_0, NC>(j, 2*(int64_t)glu_bytes(M5R_Q8_0), col, h, hs, smem, f, out);
    else down_job<TY, NC>(j, skip, col, h, hs, smem, f, out);
}

// A hyper-connection: out = mean over the 4 streams of sigmoid(up*silu(lo/4))*xn.  up: Q8_0 records, 8192 rows of 256.
// A block has 32 of the 2048 results, a warp a stream.
// q8, qs: the results in int8 too, for the next product, when not NULL.
static __global__ void mix(float *__restrict__ out, const float *__restrict__ xn, const float *__restrict__ lo, const char *__restrict__ up, int8_t *__restrict__ q8, float2 *__restrict__ qs) {
    constexpr int RB = 32*m5r_bytes_dev(M5R_Q8_0);
    __shared__ __align__(16) int8_t nq[256];
    __shared__ __align__(16) float2 ns[8];
    __shared__ float f[4][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tile = blockIdx.x, t = blockIdx.y;
    const char *const w = up + (int64_t)(warp*(QX_WIDTH/32) + tile)*RB;
    ahead<RB> x; float y;
    ask<RB>(x, w, lane);
#ifdef __HIP_PLATFORM_AMD__
    y = xn[((int64_t)t*4 + warp)*QX_WIDTH + tile*32 + lane];
#else
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(y) : "l"(xn + ((int64_t)t*4 + warp)*QX_WIDTH + tile*32 + lane));      // on its way with the record: one wait instead of two
#endif
    if (warp < 2) {
        const float4 v = ((const float4 *)(lo + (int64_t)t*256))[threadIdx.x];
        put4(make_float4(silu(0.25f*v.x), silu(0.25f*v.y), silu(0.25f*v.z), silu(0.25f*v.w)), threadIdx.x, nq, ns);
    }
    __syncthreads();
    asked<RB>(x);
    const cols_t c[1] = {{nq, ns}};
    float a[1] = {0.0f};
    rec_t<M5R_Q8_0> R;
    fetch<M5R_Q8_0>(R, w, lane);
    mul<M5R_Q8_0, 1>(a, R, c, 0, (const uint8_t *)0);
    f[warp][lane] = y/(1.0f + expf(-a[0]));
    __syncthreads();
    if (warp == 0) {
        const float v = 0.25f*((f[0][lane] + f[1][lane]) + (f[2][lane] + f[3][lane]));
        const int64_t at = (int64_t)t*QX_WIDTH + tile*32 + lane;
        out[at] = v;
        if (q8) put1(v, at, q8, qs);
    }
}

// The choices of the router for the host, then the number of this launch, counted on the card: the launch is the same every time.
static __global__ void tell(const int *__restrict__ sel, int *__restrict__ host, volatile int *flag, int *count, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) host[i] = sel[i];
    __syncthreads();
    if (threadIdx.x == 0) { const int seq = ++*count; __threadfence_system(); *flag = seq; __threadfence_system(); }
}
}  // namespace qx
