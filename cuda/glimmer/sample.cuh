// Candidates of the top-k sampler: exact, any row where the bound fails is flagged for the host.
#pragma once
#include "layout.cuh"

#define GL_CHUNK  64
#define GL_NCHUNK (GL_VOCAB/GL_CHUNK)       // 3157
#define GL_CAND   252
struct gl_cand { int n, pad[7]; float v[GL_CAND]; int id[GL_CAND]; };   // n < 0: too many, read the logits

// The k-th largest chunk maximum (gl_share computes them) bounds the k-th largest value from below: only chunks
// reaching it are read again.  Its first 20 bits do: a lower bound keeps a few more candidates, never fewer.
static __global__ void gl_topk(const float *x, const float *mx, gl_cand *out, int k) {
    __shared__ float m[GL_NCHUNK];
    __shared__ int list[GL_NCHUNK], cnt[2];
    const int row = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    if (tid < 2) cnt[tid] = 0;
    for (int i = tid; i < GL_NCHUNK; i += nt) m[i] = mx[row*GL_NCHUNK + i];
    const auto key = [](float f) { const int b = __float_as_int(f); return b < 0 ? ~(uint32_t)b : (uint32_t)b | 0x80000000u; };
    __syncthreads();
    uint32_t lo = 0;
    for (int bit = 31; bit >= 12; --bit) {
        const uint32_t tr = lo | (1u << bit);
        int c = 0;
        for (int i0 = 0; i0 < GL_NCHUNK; i0 += nt) c += __syncthreads_count(i0 + tid < GL_NCHUNK && key(m[i0 + tid]) >= tr);
        if (c >= k) lo = tr;
    }
    for (int i = tid; i < GL_NCHUNK; i += nt) if (key(m[i]) >= lo) list[atomicAdd(&cnt[0], 1)] = i;
    __syncthreads();
    const int nl = cnt[0];
    const float *xr = x + (int64_t)row*GL_VOCAB;
    for (int i = tid; i < nl*GL_CHUNK; i += nt) {
        const int id = list[i/GL_CHUNK]*GL_CHUNK + i%GL_CHUNK;
        const float v = xr[id];
        if (key(v) >= lo) {
            const int j = atomicAdd(&cnt[1], 1);
            if (j < GL_CAND) { out[row].v[j] = v; out[row].id[j] = id; }
        }
    }
    __syncthreads();
    if (tid == 0) out[row].n = cnt[1] <= GL_CAND ? cnt[1] : -1;
}

// Exact top k <= 16 of a row, sorted (value, then id): ids and values.
struct gl_top16 { int id[16]; float v[16]; };
static __global__ void gl_sort16(const gl_cand *c, gl_top16 *out, int k) {
    const int row = blockIdx.x, n = c[row].n < 0 ? GL_CAND : c[row].n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = c[row].v[i]; const int id = c[row].id[i];
        int rank = 0;
        for (int j = 0; j < n && rank < k; ++j) rank += c[row].v[j] > v || (c[row].v[j] == v && c[row].id[j] < id);
        if (rank < k) { out[row].id[rank] = id; out[row].v[rank] = v; }
    }
}
