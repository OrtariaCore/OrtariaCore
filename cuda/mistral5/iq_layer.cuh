// Kernels between the packed products of a decoded token (T <= 4), several steps in each launch: a step alone costs 1 to 3 us
// of start and end, more than its work.
#pragma once
#include "iq.cuh"

namespace m5iq {

static __device__ __forceinline__ float sigmoid1(float x) { return 1.0f/(1.0f + expf(-x)); }
static __device__ __forceinline__ float dot4(float4 a) { return a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w; }
// sums over the block
template <int N> static __device__ __forceinline__ void total(float (&v)[N], float *sh) {
    const int warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int k = 0; k < N; ++k) {
#pragma unroll
        for (int o = 16; o; o >>= 1) v[k] += __shfl_xor_sync(0xFFFFFFFFu, v[k], o);
        if ((threadIdx.x & 31) == 0) sh[k*nw + warp] = v[k];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < N; ++k) { v[k] = 0.0f; for (int i = 0; i < nw; ++i) v[k] += sh[k*nw + i]; }
    __syncthreads();
}

#define IQ_E 3072
#define IQ_WR 3
// Layer norm of four of the 3072 values of a block of 768 threads.
static __device__ __forceinline__ float4 layer_norm(const float4 y, const float *g, const float *b, int i, float *sh) {
    float m[1] = {y.x + y.y + y.z + y.w};
    total<1>(m, sh);
    const float mean = m[0]/(float)IQ_E;
    const float4 d = make_float4(y.x - mean, y.y - mean, y.z - mean, y.w - mean);
    m[0] = dot4(d);
    total<1>(m, sh);
    const float z = rsqrtf(m[0]/(float)IQ_E + 1e-6f); const float4 u = ((const float4 *)g)[i], v = ((const float4 *)b)[i];
    return make_float4(d.x*z*u.x + v.x, d.y*z*u.y + v.y, d.z*z*u.z + v.z, d.w*z*u.w + v.w);
}
// A reader of the wide residual: RMS norm of a weighted sum of the streams, as floats and as int8; then a layer norm of that.
struct turn_read { const float *logit, *norm; float *out; int8_t *q; float2 *s; const float *ln_g, *ln_b; float *ln_out; };
struct turn_args {
    float *R; const float *u, *u_add, *write_logit, *retain_logit; float max_forget, eps;      // R <- u, when there is one
    int n; turn_read r[2]; int T;
    const float *latent; int8_t *lq; float2 *ls;                                               // quantized by one more block
};
static __global__ void __launch_bounds__(768, 1) turn(const turn_args a) {
    const int t = blockIdx.x, i = threadIdx.x;
    if (t == a.T) { if (i < a.T*(IQ_LD/4)) put4(((const float4 *)a.latent)[i], i, a.lq, a.ls); return; }
    __shared__ float w[4][IQ_WR], sh[2*24];
    if (i < 4*IQ_WR) {
        const int k = i/IQ_WR, s = i % IQ_WR;
        if (k < 2) { if (k < a.n) w[k][s] = sigmoid1(a.r[k].logit[s]); }
        else if (a.u) w[k][s] = k == 2 ? 2.0f*sigmoid1(a.write_logit[s]) : 1.0f - a.max_forget*sigmoid1(-a.retain_logit[s]);
    }
    float4 v[IQ_WR];
    float4 *const R = (float4 *)a.R + (int64_t)t*IQ_WR*(IQ_E/4) + i;
#pragma unroll
    for (int s = 0; s < IQ_WR; ++s) v[s] = R[s*(IQ_E/4)];
    float4 u = make_float4(0, 0, 0, 0);
    if (a.u) {
        u = ((const float4 *)a.u)[(int64_t)t*(IQ_E/4) + i];
        if (a.u_add) { const float4 z = ((const float4 *)a.u_add)[(int64_t)t*(IQ_E/4) + i]; u.x += z.x; u.y += z.y; u.z += z.z; u.w += z.w; }
    }
    __syncthreads();
    if (a.u)
#pragma unroll
        for (int s = 0; s < IQ_WR; ++s) {
            const float p = w[2][s], d = w[3][s];
            v[s] = make_float4(d*v[s].x + p*u.x, d*v[s].y + p*u.y, d*v[s].z + p*u.z, d*v[s].w + p*u.w);
            R[s*(IQ_E/4)] = v[s];
        }
    float4 y[2]; float ss[2] = {0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < 2; ++k) if (k < a.n) {
        y[k] = make_float4(0, 0, 0, 0);
#pragma unroll
        for (int s = 0; s < IQ_WR; ++s) { const float p = w[k][s]; y[k].x += p*v[s].x; y[k].y += p*v[s].y; y[k].z += p*v[s].z; y[k].w += p*v[s].w; }
        ss[k] = dot4(y[k]);
    }
    if (!a.n) return;
    total<2>(ss, sh);
    const int at = t*(IQ_E/4) + i;
#pragma unroll
    for (int k = 0; k < 2; ++k) if (k < a.n) {
        const turn_read &r = a.r[k];
        const float f = rsqrtf(ss[k]/(float)IQ_E + a.eps); const float4 n = ((const float4 *)r.norm)[i];
        y[k] = make_float4(y[k].x*f*n.x, y[k].y*f*n.y, y[k].z*f*n.z, y[k].w*f*n.w);
        if (r.out) ((float4 *)r.out)[at] = y[k];
        put4(y[k], at, r.q, r.s);
        if (r.ln_out) ((float4 *)r.ln_out)[at] = layer_norm(y[k], r.ln_g, r.ln_b, i, sh);
    }
}

// The same without streams, for the draft layer: x = the sum of up to 3 inputs, then its readers.  A block does one join of one token.
struct join_read { const float *norm; float *out; int8_t *q; float2 *s; const float *ln_g, *ln_b; int8_t *lq; float2 *ls; };
struct join_one { const float *x[3]; float *sum; int n, stride; join_read r[2]; };          // stride: from a token to the next one, in q
struct join_args { join_one j[2]; int T; float eps; };
static __global__ void __launch_bounds__(768) join(const join_args a) {
    const int t = blockIdx.x, i = threadIdx.x, at = t*(IQ_E/4) + i;
    const join_one &j = a.j[blockIdx.y];
    __shared__ float sh[24];
    float4 v = ((const float4 *)j.x[0])[at];
#pragma unroll
    for (int k = 1; k < 3; ++k) if (j.x[k]) { const float4 z = ((const float4 *)j.x[k])[at]; v.x += z.x; v.y += z.y; v.z += z.z; v.w += z.w; }
    if (j.sum) ((float4 *)j.sum)[at] = v;
    float ss[1] = {dot4(v)};
    total<1>(ss, sh);
    const float f = rsqrtf(ss[0]/(float)IQ_E + a.eps);
    for (int k = 0; k < j.n; ++k) {
        const join_read &r = j.r[k];
        const float4 n = ((const float4 *)r.norm)[i], y = make_float4(v.x*f*n.x, v.y*f*n.y, v.z*f*n.z, v.w*f*n.w);
        if (r.out) ((float4 *)r.out)[at] = y;
        put4(y, t*(j.stride/4) + i, r.q, r.s);
        if (r.lq) put4(layer_norm(y, r.ln_g, r.ln_b, i, sh), at, r.lq, r.ls);
    }
}

// GDP output: o * silu(gate), RMS norm of each group of 64, int8.  A block has 4 groups.
static __global__ void __launch_bounds__(256) gdp_out(const float *__restrict__ o, const float *__restrict__ gate, const float *__restrict__ w, int8_t *__restrict__ q, float2 *__restrict__ s, int dim, float eps) {
    const int c = blockIdx.x*256 + threadIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t at = (int64_t)blockIdx.y*dim + c;
    __shared__ float sh[8];
    const float g = gate[at], v = o[at]*(g/(1.0f + expf(-g)));
    float ss = v*v;
#pragma unroll
    for (int k = 16; k; k >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, k);
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    const float x = v*rsqrtf((sh[warp & ~1] + sh[warp | 1])/64.0f + eps)*w[c];
    float m = fabsf(x);
#pragma unroll
    for (int k = 16; k; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, k));
    const float r = m > 0.0f ? 127.0f/m : 0.0f, d = m*(1.0f/127.0f);
    int n = __float2int_rn(x*r);
    q[at] = (int8_t)n;
#pragma unroll
    for (int k = 16; k; k >>= 1) n += __shfl_xor_sync(0xFFFFFFFFu, n, k);
    if (lane == 0) s[at >> 5] = make_float2(d, d*(float)n);
}

// Routed experts of a token: weighted sum, RMS norm, int8.  J: only the pairs of this table were computed (one token).
// cpu: two words, a bit for each pair the processor computes, then the value of *done once these are in hx.
static __global__ void __launch_bounds__(192) gather(const float *__restrict__ x, const int *__restrict__ idx, const float *__restrict__ w, const float *__restrict__ norm,
                                                     int8_t *__restrict__ q, float2 *__restrict__ s, int K, float eps, const jobs *__restrict__ J,
                                                     const int *__restrict__ cpu, const volatile int *done, const float *hx) {
    const int t = blockIdx.x, i = threadIdx.x;
    const uint32_t far = cpu ? (uint32_t)((((uint64_t)(uint32_t)cpu[1] << 32 | (uint32_t)cpu[0]) >> (t*K)) & ((1u << K) - 1u)) : 0u;
    if (far) {
        if (i == 0) { while ((int)((uint32_t)*done - (uint32_t)cpu[2]) < 0) {} __threadfence(); }
        __syncthreads();
#ifdef __HIP_PLATFORM_AMD__
        __threadfence_system();      // hx is in host memory and read by every lane, on either half of the work group's processor
#endif
    }
    __shared__ float sh[6];
    uint32_t there = 0xFFFFFFFFu;
    if (J) { there = 0; for (int e = 0; e < J->n; ++e) there |= 1u << ((const int *)&J->j[K])[J->j[e].first]; }
    float4 y = make_float4(0, 0, 0, 0);
    for (int k = 0; k < K; ++k) if (idx[t*K + k] >= 0 && ((there >> k) & 1)) {
        const float p = w[t*K + k]; const float4 v = ((const float4 *)((far >> k) & 1 ? hx : x))[(int64_t)(t*K + k)*(IQ_LD/4) + i];
        y.x += p*v.x; y.y += p*v.y; y.z += p*v.z; y.w += p*v.w;
    }
    float ss[1] = {dot4(y)};
    total<1>(ss, sh);
    const float f = rsqrtf(ss[0]/(float)IQ_LD + eps); const float4 n = ((const float4 *)norm)[i];
    put4(make_float4(y.x*f*n.x, y.y*f*n.y, y.z*f*n.z, y.w*f*n.w), t*(IQ_LD/4) + i, q, s);
}

// The turn of the routed experts, launched ahead on the other stream: waits for the router, picks, tells the host, waits for the table of experts.
// Nothing has to be launched while the card waits.  `blocks` of the router's launch add up in r.count.
static __global__ void __launch_bounds__(384) order(const route r, int T, int blocks /* 0: already picked */, const volatile int *host /* NULL: no table yet */, int *out, int n4, const volatile int *ready, const int *places) {
    __shared__ __align__(16) uint8_t tmp[512];
    const int i = threadIdx.x;
    if (blocks) {
    if (i == 0) { const volatile int *const c = r.count; while (*c < blocks) {} *r.count = 0; __threadfence(); }
    __syncthreads();
    if (i < T*32) pick(r, r.logits, i >> 5, tmp);
    for (int k = i; k < T*r.cols/4; k += blockDim.x) put4(((const float4 *)r.latent)[k], k, r.q, r.s);
    if (r.hq) for (int k = i; k < T*r.cols/4; k += blockDim.x) put4(((const float4 *)r.latent)[k], k, r.hq, r.hs);
    __threadfence_system();
    __syncthreads();
    if (i == 0) *(volatile int *)r.host = 1;
    }
    if (!host) return;
    if (places) {      // the table of m5_packed_jobs() in ds4.c, for experts that are all there
        const int n = T*r.K;
        int *const e = (int *)tmp, *const lead = e + 60;     // the experts, then the first pair of each
        static_assert(sizeof(tmp) >= 120*sizeof(int), "4 tokens of 15 experts");
        if (i < n) e[i] = r.idx[i];
        __syncthreads();
        if (i < n) { int j = 0; while (e[j] != e[i]) ++j; lead[i] = j; }
        __syncthreads();
        int before = 0, jobs = 0, mine = 0, all = 0, leads = 0;     // pairs of the experts before this one, those experts, its pairs before this one
        if (i < n) for (int j = 0; j < n; ++j) {
            if (lead[j] < lead[i]) { ++before; jobs += lead[j] == j; }
            else if (lead[j] == lead[i]) { mine += j < i; ++all; }
            leads += lead[j] == j;
        }
        if (i == 0) ((int4 *)out)[0] = make_int4(leads, 0, 0, 0);
        if (i < n) out[4 + 4*n + before + mine] = i;
        if (i < n && lead[i] == i) ((int4 *)out)[1 + jobs] = make_int4(places[2*e[i]], places[2*e[i] + 1], all, before);
        return;
    }
    if (i == 0) {
        while (!host[0]) {}
        // jobs::hold.  Late experts wait in many blocks, up to all the places of the card.  Uploads do without a place, but not
        // the copies inside the card that come before them when a slot is written back: then only this block waits.
#ifndef __HIP_PLATFORM_AMD__      /* there, the experts wait for an event: see other_turn() in iq.cuh */
        if (host[7]) while ((int)((uint32_t)*ready - (uint32_t)host[6]) < 0) {}
#endif
        __threadfence();
    }
    __syncthreads();
    if (i < n4) ((int4 *)out)[i] = make_int4(host[4*i + 4], host[4*i + 5], host[4*i + 6], host[4*i + 7]);
}
}  // namespace m5iq
