// Kernels of the DFlash2 draft: 5 causal layers over a block of 8, a window of 2048 states of the model, a pair selector.
// The order of the operations follows Strata (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors), see licenses/.
#pragma once
#include <cuda_fp16.h>
#include "draft.h"
#include "../mistral5/put.cuh"

namespace qd {
enum { H = QD_WIDTH, B = QD_BLOCK, HEADS = 16, KV = 2, D = 128, FF = 6144, LAYERS = 5, RANK = 256, GROUPS = 128, TOP = 16,
       WINDOW = 2048, RING = 2112, SLOTS = RING + B, CHUNKS = 8, CHUNK = SLOTS/CHUNKS };
static_assert(SLOTS % CHUNKS == 0, "chunks");
#define QD_NONE (-1e30f)
// What changes from a block to the next, read from the card: a captured graph finds the new values at the same place.
struct params { uint32_t lo, end; int anchor; float pen; };

static __device__ __forceinline__ float wsum(float x) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
static __device__ __forceinline__ float bsum(float x, float *red, int warps) {
    x = wsum(x);
    if (!(threadIdx.x & 31)) red[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < warps; ++i) s += red[i];
    __syncthreads();
    return s;
}

// q, s, here and below: the results in int8 too, for the next product, when not NULL; floats nobody else reads are then not written.
// out = v / rms(v) * gamma, v[i]: value i*256 + thread of row `row`
static __device__ __forceinline__ void normed(const float (&v)[H/256], int row, float *out, const float *gamma, float *red, int8_t *q, float2 *s) {
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < H/256; ++i) ss = fmaf(v[i], v[i], ss);
    const float k = rsqrtf(bsum(ss, red, 8)/H + 1e-6f);
#pragma unroll
    for (int i = 0; i < H/256; ++i) {
        const int at = row*H + i*256 + threadIdx.x;
        const float y = v[i]*k*gamma[i*256 + threadIdx.x];
        out[at] = y;
        if (q) m5iq::put1(y, at, q, s);
    }
}
static __global__ void rms(float *out, const float *x, const float *gamma, int8_t *q, float2 *s) {
    __shared__ float red[8];
    float v[H/256];
#pragma unroll
    for (int i = 0; i < H/256; ++i) v[i] = x[(size_t)blockIdx.x*H + i*256 + threadIdx.x];
    normed(v, blockIdx.x, out, gamma, red, q, s);
}
static __global__ void add(float *out, const float *x, int n, int fresh) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) out[i] = (fresh ? 0.0f : out[i]) + x[i];
}
// Two taps for each value, their weights: fixed + chosen for each group of 16 by the row itself
static __device__ __forceinline__ float tapped(const float *x, const float *dyn, const float *base, int b, int c) {
    const float v = __fmul_rn(base[c] + dyn[b*4*GROUPS + c/16], x[b*H + c]);
    return b ? fmaf(base[H + c] + dyn[b*4*GROUPS + GROUPS + c/16], x[(b - 1)*H + c], v) : v;
}
static __global__ void conv(float *out, const float *x, const float *dyn, const float *base, const float *residual, int8_t *q, float2 *s) {
    const int b = blockIdx.x;
    for (int c = threadIdx.x; c < H; c += 256) {
        const float v = tapped(x, dyn, base, b, c);
        if (q) m5iq::put1(v, b*H + c, q, s);
        else out[b*H + c] = residual ? __fadd_rn(residual[b*H + c], v) : v;
    }
}
// `conv` added to the state h, then `rms` of the new state: out, q and s
static __global__ void conv_rms(float *h, float *out, const float *x, const float *dyn, const float *base, const float *gamma, int8_t *q, float2 *s) {
    __shared__ float red[8];
    const int b = blockIdx.x; float v[H/256];
#pragma unroll
    for (int i = 0; i < H/256; ++i) {
        const int c = i*256 + threadIdx.x;
        h[b*H + c] = v[i] = __fadd_rn(h[b*H + c], tapped(x, dyn, base, b, c));
    }
    normed(v, b, out, gamma, red, q, s);
}
static __device__ __forceinline__ float turned(const float *in, const float *gamma, uint32_t pos, float *y) {      // 128 threads: RMS norm of a head, then its rotation
    const int d = threadIdx.x;
    float red = in[d]*in[d];
    red = wsum(red);
    y[d] = red;
    __syncthreads();
    const float v = in[d]*rsqrtf((y[0] + y[32] + y[64] + y[96])/D + 1e-6f)*gamma[d];
    __syncthreads();
    y[d] = v;
    __syncthreads();
    double turn = pos*exp(-9.210340371976184*1.75*(d & 63)/64.0)/6.283185307179586;       // 1e7 = e^(7 ln 10)
    turn -= rint(turn);
    float s, c; sincospif(2.0f*(float)turn, &s, &c);
    return d < 64 ? v*c - y[d + 64]*s : v*c + y[d - 64]*s;
}
static __device__ __forceinline__ void query(float *out, const float *q, const float *gamma, const params *P, int head, int row, float *y) {
    const size_t at = ((size_t)row*HEADS + head)*D;
    out[at + threadIdx.x] = turned(q + at, gamma, P->end + row, y);
}
static __global__ void queries(float *out, const float *q, const float *gamma, const params *P) { __shared__ float y[D]; query(out, q, gamma, P, blockIdx.x, blockIdx.y, y); }      // (head, row)
// keys and values: [head][slot][128]
static __device__ __forceinline__ void keep(__half *K, __half *V, const float *k, const float *v, const float *gamma, uint32_t pos, const params *P, int head, int row, float *y) {      // P: the rows are those of the block
    const size_t at = ((size_t)row*KV + head)*D;
    const uint32_t p = (P ? P->end : pos) + row;
    const size_t to = ((size_t)head*SLOTS + (P ? RING + row : p % RING))*D + threadIdx.x;
    K[to] = __float2half(turned(k + at, gamma, p, y));
    V[to] = __float2half(v[at + threadIdx.x]);
}
static __global__ void remember(__half *K, __half *V, const float *k, const float *v, const float *gamma, uint32_t pos, const params *P) { __shared__ float y[D]; keep(K, V, k, v, gamma, pos, P, blockIdx.x, blockIdx.y, y); }      // (head, row)
// `queries` and `remember` of the block in one launch: (HEADS + KV, row)
static __global__ void heads(float *out, const float *q, const float *qn, __half *K, __half *V, const float *k, const float *v, const float *kn, const params *P) {
    __shared__ float y[D];
    if (blockIdx.x < HEADS) query(out, q, qn, P, blockIdx.x, blockIdx.y, y);
    else keep(K, V, k, v, kn, 0, P, blockIdx.x - HEADS, blockIdx.y, y);
}
struct partial { float top[B], sum[B], v[B][D]; };
// A chunk of the keys of a head for the 8 rows of the block
static __global__ void look(partial *out, const float *q, const __half *K, const __half *V, const params *P) {
    const uint32_t lo = P->lo, end = P->end;
    __shared__ float Q[B][D], p[B][CHUNK], top[B], sum[B];
    const int h = blockIdx.x, first = blockIdx.y*CHUNK, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const size_t base = (size_t)(h/(HEADS/KV))*SLOTS*D;
    const int last = (int)((end + RING - 1u)%RING);                   // slot of position end - 1
    const auto age_of = [&](int slot) { return last - slot + (last < slot ? RING : 0); };      // positions between the one kept there and end - 1
    bool any = false;
    for (int i = t; i < CHUNK; i += 256) any |= first + i >= RING || (age_of(first + i) < (int)(end - lo) && age_of(first + i) + 1 < WINDOW);
    if (!__syncthreads_or(any)) {                                     // a short text: nothing there yet
        partial &o = out[h*CHUNKS + blockIdx.y];
        if (t < B) { o.top[t] = QD_NONE; o.sum[t] = 0.0f; }
        return;
    }
    for (int i = t; i < B*D; i += 256) Q[i/D][i%D] = q[((size_t)(i/D)*HEADS + h)*D + i%D];
    __syncthreads();
    for (int i = w; i < CHUNK; i += 8) {
        const int slot = first + i;
        const uint2 raw = ((const uint2 *)(K + base + (size_t)slot*D))[lane];
        float k[4], a[B];
        const uint32_t half[4] = {raw.x & 0xffffu, raw.x >> 16, raw.y & 0xffffu, raw.y >> 16};
#pragma unroll
        for (int e = 0; e < 4; ++e) { __half_raw r; r.x = (unsigned short)half[e]; k[e] = __half2float(__half(r)); }
#pragma unroll
        for (int b = 0; b < B; ++b) { const float *const x = Q[b] + lane*4; a[b] = k[0]*x[0] + k[1]*x[1] + k[2]*x[2] + k[3]*x[3]; }
#pragma unroll
        for (int n = 4, o = 1; n; n >>= 1, o <<= 1) {                 // 8 sums in 9 exchanges: after it a lane holds one of them
            const bool high = lane & o;
#pragma unroll
            for (int j = 0; j < n; ++j) { const float keep = high ? a[j + n] : a[j], give = high ? a[j] : a[j + n]; a[j] = keep + __shfl_xor_sync(0xffffffffu, give, o); }
        }
        a[0] += __shfl_xor_sync(0xffffffffu, a[0], 8); a[0] += __shfl_xor_sync(0xffffffffu, a[0], 16);
        if (lane < 8) {
            const int b = (lane & 1)*4 + (lane & 2) + (lane >> 2);
            bool seen;
            if (slot >= RING) seen = slot - RING <= b;
            else {
                const int age = age_of(slot);
                seen = age < (int)(end - lo) && age + 1 + b < WINDOW;
            }
            p[b][i] = seen ? a[0]*0.08838834764831845f : QD_NONE;
        }
    }
    __syncthreads();
    float m = QD_NONE;                                               // warp w: row w
    for (int i = lane; i < CHUNK; i += 32) m = fmaxf(m, p[w][i]);
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float s = 0.0f;
    for (int i = lane; i < CHUNK; i += 32) { const float e = p[w][i] <= 0.5f*QD_NONE ? 0.0f : expf(p[w][i] - m); p[w][i] = e; s += e; }
    s = wsum(s);
    if (!lane) { top[w] = m; sum[w] = s; }
    __syncthreads();
    partial &o = out[h*CHUNKS + blockIdx.y];
    if (t < B) { o.top[t] = top[t]; o.sum[t] = sum[t]; }
    const int d = t & (D - 1), g = (t >> 7)*4;
    float acc[4] = {};
    for (int i = 0; i < CHUNK; ++i) {
        if (p[g][i] == 0.0f && p[g + 1][i] == 0.0f && p[g + 2][i] == 0.0f && p[g + 3][i] == 0.0f) continue;
        const float v = __half2float(V[base + (size_t)(first + i)*D + d]);
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[b] += p[g + b][i]*v;
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) o.v[g + b][d] = acc[b];
}
static __global__ void merge(float *out, const partial *in, int8_t *q, float2 *qs) {       // (head, row)
    const partial *const p = in + blockIdx.x*CHUNKS; const int b = blockIdx.y;
    float m = QD_NONE, s = 0.0f, v = 0.0f;
    for (int c = 0; c < CHUNKS; ++c) if (p[c].sum[b] > 0.0f) m = fmaxf(m, p[c].top[b]);
    for (int c = 0; c < CHUNKS; ++c) if (p[c].sum[b] > 0.0f) { const float e = expf(p[c].top[b] - m); s += e*p[c].sum[b]; v += e*p[c].v[b][threadIdx.x]; }
    const int at = (b*HEADS + blockIdx.x)*D + threadIdx.x;
    if (q) m5iq::put1(v/s, at, q, qs); else out[at] = v/s;
}
static __global__ void gated(float *out, const float *g, const float *u, int n, int8_t *q, float2 *s) {      // n: a multiple of 256
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = g[i]/(1.0f + expf(-g[i]))*u[i];
    if (q) m5iq::put1(v, i, q, s); else out[i] = v;
}

// ---- The best of a row of logits: maxima of 256 values, then only the buckets that can hold a winner
// A presence penalty is taken off the tokens of `mask`, and off tok[0 .. row] in row `row`: the same subtraction as on the host.
struct rules { const uint32_t *mask; const params *P; float pen; int n; int tok[B]; };       // P: its penalty counts
static __device__ __forceinline__ float allowed(const rules &r, float pen, int row, int id, float v) {
    if (pen == 0.0f) return v;
    bool there = r.mask[id >> 5] >> (id & 31) & 1u;
    for (int i = 0; i < r.n && i <= row; ++i) there |= r.tok[i] == id;
    return there ? v - pen : v;
}
static __global__ void maxima(float *out, const float *x, int V, const rules R) {   // (8 buckets, row)
    const float pen = R.P ? R.P->pen : R.pen;
    const int bucket = blockIdx.x*8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (bucket*256 >= V) return;
    const float *const r = x + (size_t)blockIdx.y*V + bucket*256;
    float m = -3.4e38f;
    for (int i = lane; i < 256 && bucket*256 + i < V; i += 32) m = fmaxf(m, allowed(R, pen, blockIdx.y, bucket*256 + i, r[i]));
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (!lane) out[(size_t)blockIdx.y*((V + 255)/256) + bucket] = m;
}
static __device__ __forceinline__ void best_of(float &v, int &at, float *sv, int *si) {        // 256 threads; ties to the lower index
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, v, o); const int j = __shfl_xor_sync(0xffffffffu, at, o);
        if (a > v || (a == v && j < at)) { v = a; at = j; }
    }
    const int w = threadIdx.x >> 5;
    if (!(threadIdx.x & 31)) { sv[w] = v; si[w] = at; }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) if (sv[i] > v || (sv[i] == v && si[i] < at)) { v = sv[i]; at = si[i]; }
    __syncthreads();
}
enum { MOST = 32, PER = 4 };                                          // up to 4*256 buckets of 256 values
static __global__ void best(int *token, float *value, const float *x, const float *mx, int V, int k, const rules R) {
    const float pen = R.P ? R.P->pen : R.pen;
    __shared__ float sv[8]; __shared__ int si[8];
    const int n = (V + 255)/256, t = threadIdx.x;
    const float *const r = x + (size_t)blockIdx.x*V, *const m = mx + (size_t)blockIdx.x*n;
    float a[PER], v[MOST]; int pick[MOST];
#pragma unroll
    for (int i = 0; i < PER; ++i) a[i] = t + i*256 < n ? m[t + i*256] : -INFINITY;
    for (int c = 0; c < k; ++c) {
        float b = a[0]; int at = t;
#pragma unroll
        for (int i = 1; i < PER; ++i) if (a[i] > b) { b = a[i]; at = t + i*256; }
        best_of(b, at, sv, si);
        pick[c] = at;
        if ((at & 255) == t) a[at >> 8] = -INFINITY;
    }
    for (int c = 0; c < k; ++c) { const int i = pick[c]*256 + t; v[c] = i < V ? allowed(R, pen, blockIdx.x, i, r[i]) : -INFINITY; }
    for (int c = 0; c < k; ++c) {
        float b = -INFINITY; int at = 0x7fffffff;
        for (int i = 0; i < k; ++i) { const int id = pick[i]*256 + t; if (v[i] > b || (v[i] == b && id < at)) { b = v[i]; at = id; } }
        best_of(b, at, sv, si);
        for (int i = 0; i < k; ++i) if (pick[i]*256 + t == at) v[i] = -INFINITY;
        if (!t) { token[blockIdx.x*k + c] = at; value[blockIdx.x*k + c] = b; }
    }
}
// Codebooks: rows of 256 codes and 8 scales, int8 and floats, or 4 bits and halves (quant.h).  Left to right: each
// proposal depends on the one before.  A token proposed earlier in the block is penalised like those of the mask.
enum { CODE = RANK + RANK/32*4, CODE4 = 144 };
static __device__ __forceinline__ float code(const char *book, int id, int i, bool four) {
    if (!four) { const char *const row = book + (size_t)id*CODE; return ((const int8_t *)row)[i]*((const float *)(row + RANK))[i >> 5]; }
    const uint8_t *const row = (const uint8_t *)book + (size_t)id*CODE4;
    return ((row[i >> 1] >> (i & 1)*4 & 15) - 8)*__half2float(((const __half *)(row + RANK/2))[i >> 5]);
}
static __global__ void walk(int *out, float *prob, const int *token, const float *value, const float *hp, const char *before, const char *after, bool four, const uint32_t *mask, const params *P) {
    __shared__ float vp[RANK], score[TOP]; __shared__ int prev, chosen[B];
    const int t = threadIdx.x, w = t >> 5, lane = t & 31; const float pen = P->pen;
    if (!t) prev = P->anchor;
    __syncthreads();
    for (int i = 0; i < B - 1; ++i) {
        vp[t] = code(before, prev, t, four)*hp[i*RANK + t];
        __syncthreads();
#pragma unroll
        for (int j = w*2; j < w*2 + 2; ++j) {
            const int id = token[i*TOP + j];
            float a = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) a += code(after, id, e*32 + lane, four)*vp[e*32 + lane];
            a = wsum(a);
            if (!lane) {
                bool again = false;
                if (pen != 0.0f) { for (int c = 0; c < i; ++c) again |= chosen[c] == id; again = again && !(mask[id >> 5] >> (id & 31) & 1u); }
                score[j] = value[i*TOP + j] + a - (again ? pen : 0.0f);
            }
        }
        __syncthreads();
        if (!t) {
            int bj = 0; float z = 0.0f;
            for (int j = 1; j < TOP; ++j) if (score[j] > score[bj]) bj = j;
            for (int j = 0; j < TOP; ++j) z += expf(score[j] - score[bj]);
            out[i] = chosen[i] = prev = token[i*TOP + bj]; prob[i] = 1.0f/z;
        }
        __syncthreads();
    }
}
} // namespace qd
