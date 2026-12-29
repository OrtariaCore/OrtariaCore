// The indexer of the sparse attention while reading a prompt: every token scores every key before it and keeps the best
// `top_k`.  Same FP32 products in the same order as one token at a time, so the same bits; only the grouping changes.
// Sharing one read of the keys between many tokens is also what Glimmer's longread.cuh and Strata 0.2.42 (MIT) do.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace m5_gpu {

/* e4m3 has a small enough range to be read as a half with another bias (2^8) */
__device__ __forceinline__ float m5_fp8_dq(uint32_t b) {
    const unsigned short h = (unsigned short)(((b & 0x80u) << 8) | ((b & 0x7fu) << 7));
    return __half2float(__ushort_as_half(h));
}
/* Four values of indexer key j.  IM: 0 = FP32, 1 = FP8 e4m3, 2 = INT8; a scale follows the 128 bytes of a packed key. */
template<int IM>
__device__ __forceinline__ float4 m5_idxk_ld4(const void *idx_k, uint32_t j, uint32_t c4) {
    if (IM == 0) return ((const float4 *)idx_k)[(uint64_t)j * 32u + c4];
    const uint8_t *r = (const uint8_t *)idx_k + (uint64_t)j * 132u;
    const uint32_t w = *(const uint32_t *)(r + 4u * c4);
    if (IM == 2) {
        const float s = *(const float *)(r + 128u);
        return make_float4((float)(int8_t)(w & 0xffu) * s, (float)(int8_t)((w >> 8) & 0xffu) * s,
                           (float)(int8_t)((w >> 16) & 0xffu) * s, (float)(int8_t)(w >> 24) * s);
    }
    const float s = *(const float *)(r + 128u) * 256.0f;
    return make_float4(m5_fp8_dq(w & 0xffu) * s, m5_fp8_dq((w >> 8) & 0xffu) * s,
                       m5_fp8_dq((w >> 16) & 0xffu) * s, m5_fp8_dq(w >> 24) * s);
}
/* Order-preserving IEEE-754 float -> uint32 key (NaN mapped to -FLT_MAX). */
__device__ __forceinline__ uint32_t f32_to_ord(float f) {
    if (!(f == f)) f = -3.402823466e+38f;
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

/* Scores of 32 tokens (16 on a Radeon) x 64 keys a tile, 4 heads: the 8 warps take 4 tokens each (2), a lane one head of 8 keys, so that 12
 * loads feed 32 products.  dsa_scores_tiled8_kernel made one load a product and read the keys 4 times as often. */
#ifndef __HIP_PLATFORM_AMD__
#define M5_DSA_WT 32u
#else
#define M5_DSA_WT 16u                                      /* 64 KiB a block, no more */
#endif
#define M5_DSA_WK 64u
#define M5_DSA_WX 8u                                       /* tiles of keys a block goes through */
#define M5_DSA_WIDE_SMEM ((M5_DSA_WT * 4u + M5_DSA_WK) * 128u * 4u)
template<int IM>
__global__ void __launch_bounds__(256) dsa_scores_wide_kernel(float *scores, const float *qi, const float *wi,
        const void *idx_k, uint32_t T, uint32_t pos0, uint32_t top_k, uint32_t stride) {
    enum { NT = M5_DSA_WT / 8u, NK = 8 };
    const uint32_t t0 = blockIdx.y * M5_DSA_WT;
    if (t0 >= T) return;
    const uint32_t nt = (T - t0) < M5_DSA_WT ? (T - t0) : M5_DSA_WT, seq_max = pos0 + t0 + nt;
    if (seq_max <= top_k) return;
    extern __shared__ __align__(16) float4 wide_smem[];
    float4 *const sq = wide_smem;                                /* [token][d/4][head]: the heads of a load are neighbours */
    float4 *const sk = wide_smem + M5_DSA_WT * 32u * 4u;         /* [key % 8][d/4][key / 8]: so are its keys */
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, h = lane & 3u, kg = lane >> 2;
    for (uint32_t i = tid; i < M5_DSA_WT * 128u; i += 256u) {
        const uint32_t tt = i >> 7, r = i & 127u;           /* r = head * 32 + d/4 */
        sq[(tt * 32u + (r & 31u)) * 4u + (r >> 5)] = tt < nt ? ((const float4 *)qi)[(uint64_t)(t0 + tt) * 128u + r] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float w[NT][4];
#pragma unroll
    for (uint32_t t = 0; t < NT; t++)
#pragma unroll
        for (uint32_t i = 0; i < 4u; i++) w[t][i] = warp * NT + t < nt ? wi[(uint64_t)(t0 + warp * NT + t) * 4u + i] : 0.0f;
    for (uint32_t j0 = blockIdx.x * M5_DSA_WK; j0 < seq_max; j0 += gridDim.x * M5_DSA_WK) {
        const uint32_t nk = (seq_max - j0) < M5_DSA_WK ? (seq_max - j0) : M5_DSA_WK;
        for (uint32_t i = tid; i < M5_DSA_WK * 32u; i += 256u) {
            const uint32_t k = i >> 5;
            sk[((k & 7u) * 32u + (i & 31u)) * 8u + (k >> 3)] = k < nk ? m5_idxk_ld4<IM>(idx_k, j0 + k, i & 31u) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        __syncthreads();
        float acc[NT][NK];
#pragma unroll
        for (uint32_t t = 0; t < NT; t++)
#pragma unroll
            for (uint32_t k = 0; k < NK; k++) acc[t][k] = 0.0f;
        const float4 *pq = sq + warp * NT * 128u + h, *pk = sk + kg;
        for (uint32_t d = 0; d < 32u; d++, pq += 4, pk += 8) {
            float4 q[NT], y[NK];
#pragma unroll
            for (uint32_t t = 0; t < NT; t++) q[t] = pq[t * 128u];
#pragma unroll
            for (uint32_t k = 0; k < NK; k++) y[k] = pk[k * 256u];
#pragma unroll
            for (uint32_t t = 0; t < NT; t++)
#pragma unroll
                for (uint32_t k = 0; k < NK; k++) acc[t][k] = fmaf(q[t].x, y[k].x, acc[t][k]);
#pragma unroll
            for (uint32_t t = 0; t < NT; t++)
#pragma unroll
                for (uint32_t k = 0; k < NK; k++) acc[t][k] = fmaf(q[t].y, y[k].y, acc[t][k]);
#pragma unroll
            for (uint32_t t = 0; t < NT; t++)
#pragma unroll
                for (uint32_t k = 0; k < NK; k++) acc[t][k] = fmaf(q[t].z, y[k].z, acc[t][k]);
#pragma unroll
            for (uint32_t t = 0; t < NT; t++)
#pragma unroll
                for (uint32_t k = 0; k < NK; k++) acc[t][k] = fmaf(q[t].w, y[k].w, acc[t][k]);
        }
#pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
            const uint32_t tt = warp * NT + t, seq_len = pos0 + t0 + tt + 1u;
#pragma unroll
            for (uint32_t k = 0; k < NK; k++) {
                const float dp = acc[t][k], d1 = __shfl_down_sync(0xffffffffu, dp, 1), d2 = __shfl_down_sync(0xffffffffu, dp, 2), d3 = __shfl_down_sync(0xffffffffu, dp, 3);
                const uint32_t j = j0 + kg * 8u + k;
                if (h == 0u && tt < nt && seq_len > top_k && j < seq_len) {
                    float s = 0.0f;
                    if (dp > 0.0f) s = fmaf(w[t][0], dp, s);
                    if (d1 > 0.0f) s = fmaf(w[t][1], d1, s);
                    if (d2 > 0.0f) s = fmaf(w[t][2], d2, s);
                    if (d3 > 0.0f) s = fmaf(w[t][3], d3, s);
                    scores[(uint64_t)(t0 + tt) * stride + j] = s;
                }
            }
        }
        __syncthreads();
    }
}

/* DSA top-k for top_k > 64 with 1024 threads, 4-way unrolled loads, warp-
 * aggregated histogram atomics and a warp-parallel bin search. Same threshold
 * and same deterministic ordered emission as dsa_topk_kernel (bit-identical sel). */
__device__ __forceinline__ void dsa_topk_full(int32_t *dst, const float *sc, uint32_t seq_len, uint32_t top_k, uint32_t *hist) {
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5u;
    const uint32_t nthr = blockDim.x, nw = nthr >> 5u;
    /* 3-pass radix select (11 + 11 + 10 bits = 32 bits): 25% fewer passes and 8x less
     * histogram atomic contention than 4x8-bit, bit-identical threshold & emission. */
    __shared__ uint32_t sh_prefix, sh_need;
    if (tid == 0) { sh_prefix = 0u; sh_need = top_k; }
    const int shifts[3] = { 21, 10, 0 };
    const uint32_t nbins_arr[3] = { 2048u, 2048u, 1024u };
    const uint32_t bmasks[3] = { 0x7ffu, 0x7ffu, 0x3ffu };
    const uint32_t pmasks[3] = { 0u, ~0u << 21, ~0u << 10 };
    for (int pass = 0; pass < 3; pass++) {
        const int shift = shifts[pass];
        const uint32_t nbins = nbins_arr[pass];
        const uint32_t bmask = bmasks[pass];
        const uint32_t mask = pmasks[pass];
        for (uint32_t i = tid; i < nbins; i += nthr) hist[i] = 0u;
        __syncthreads();
        const uint32_t prefix = sh_prefix;
        for (uint32_t j0 = 0; j0 < seq_len; j0 += 4u * nthr) {
            uint32_t u[4];
#pragma unroll
            for (uint32_t k = 0; k < 4u; k++) {
                const uint32_t j = j0 + k * nthr + tid;
                u[k] = j < seq_len ? f32_to_ord(sc[j]) : 0u;
            }
#pragma unroll
            for (uint32_t k = 0; k < 4u; k++) {
                const uint32_t j = j0 + k * nthr + tid;
                const bool in = j < seq_len && (u[k] & mask) == prefix;
                const uint32_t bin = in ? ((u[k] >> shift) & bmask) : 0x1000u;
                const uint32_t peers = __match_any_sync(0xffffffffu, bin);
                if (in && lane == (uint32_t)(__ffs(peers) - 1)) atomicAdd(&hist[bin], (uint32_t)__popc(peers));
            }
        }
        __syncthreads();
        if (wid == 0) {
            /* lane l owns (nbins/32) descending bins */
            const uint32_t per_lane = nbins >> 5u;
            const uint32_t need = sh_need;
            const uint32_t top_bin = (nbins - 1u) - per_lane * lane;
            uint32_t s = 0u;
            for (uint32_t b = 0; b < per_lane; b++) s += hist[top_bin - b];
            uint32_t incl = s;
#pragma unroll
            for (uint32_t o = 1; o < 32u; o <<= 1) {
                const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += v;
            }
            const uint32_t excl = incl - s;
            if (excl < need && need <= incl) {
                uint32_t nd = need - excl;
                for (uint32_t b = 0; b < per_lane; b++) {
                    const uint32_t bin = top_bin - b;
                    const uint32_t c = hist[bin];
                    if (c < nd) nd -= c;
                    else { sh_prefix = prefix | (bin << shift); sh_need = nd; break; }
                }
            }
        }
        __syncthreads();
    }
    const uint32_t thresh = sh_prefix;
    __shared__ uint32_t sh_gt[32], sh_eq[32];
    const uint32_t seg = (((seq_len + nw - 1u) / nw) + 127u) & ~127u;
    const uint32_t lo = wid * seg;
    const uint32_t hi = (lo + seg) < seq_len ? (lo + seg) : seq_len;
    uint32_t ngt = 0u, neq = 0u;
    for (uint32_t j0 = lo; j0 < hi; j0 += 128u) {
        uint32_t u[4];
#pragma unroll
        for (uint32_t k = 0; k < 4u; k++) { const uint32_t j = j0 + 32u * k + lane; u[k] = j < hi ? f32_to_ord(sc[j]) : 0u; }
#pragma unroll
        for (uint32_t k = 0; k < 4u; k++) {
            const uint32_t j = j0 + 32u * k + lane;
            ngt += __popc(__ballot_sync(0xffffffffu, j < hi && u[k] > thresh));
            neq += __popc(__ballot_sync(0xffffffffu, j < hi && u[k] == thresh));
        }
    }
    if (lane == 0) { sh_gt[wid] = ngt; sh_eq[wid] = neq; }
    __syncthreads();
    uint32_t bgt = 0u, beq = 0u, G = 0u;
    for (uint32_t w = 0; w < nw; w++) {
        if (w < wid) { bgt += sh_gt[w]; beq += sh_eq[w]; }
        G += sh_gt[w];
    }
    const uint32_t lmask = (1u << lane) - 1u;
    for (uint32_t j0 = lo; j0 < hi; j0 += 128u) {
        uint32_t u[4];
#pragma unroll
        for (uint32_t k = 0; k < 4u; k++) { const uint32_t j = j0 + 32u * k + lane; u[k] = j < hi ? f32_to_ord(sc[j]) : 0u; }
#pragma unroll
        for (uint32_t k = 0; k < 4u; k++) {
            const uint32_t j = j0 + 32u * k + lane;
            const bool gt = j < hi && u[k] > thresh;
            const bool eq = j < hi && u[k] == thresh;
            const uint32_t bg = __ballot_sync(0xffffffffu, gt);
            const uint32_t be = __ballot_sync(0xffffffffu, eq);
            if (gt) { const uint32_t p = bgt + __popc(bg & lmask); if (p < top_k) dst[p] = (int32_t)j; }
            if (eq) { const uint32_t p = G + beq + __popc(be & lmask); if (p < top_k) dst[p] = (int32_t)j; }
            bgt += __popc(bg); beq += __popc(be);
        }
    }
}
__global__ void __launch_bounds__(1024) dsa_topk_big_kernel(int32_t *sel, const float *scores,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t top_k, uint32_t stride) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t seq_len = (d_pos0 ? *d_pos0 : pos0_arg) + t + 1u;
    if (seq_len <= top_k) return;
    __shared__ uint32_t hist[2048];
    dsa_topk_full(sel + (uint64_t)t * top_k, scores + (uint64_t)t * stride, seq_len, top_k, hist);
}

/* The top_k best scores of each token, in the order dsa_topk_big_kernel gives: those above the threshold by position, then
 * the first of those equal to it.  That kernel reads the scores five times.  Here one read counts them in bins of 1/128 of
 * an octave, a second one keeps those from the bin of the threshold up, and the exact choice is made among these, in shared
 * memory.  When that cannot work (many equal scores, a threshold out of the bins), the block does as the other kernel. */
#ifndef __HIP_PLATFORM_AMD__
#define M5_DSA_CAND 6144u
#else
#define M5_DSA_CAND 4032u                            /* 64 KiB a block, no more: the bins are where the bits will be */
#endif
#define M5_DSA_PICK_SMEM (M5_DSA_CAND * 8u + 8192u * 4u)
#define M5_DSA_PICK_MAX 262144u
#define M5_DSA_PICK_MIN 65536u                       /* keys: under that, dsa_topk_big_kernel is faster */
__global__ void __launch_bounds__(1024) dsa_pick_kernel(int32_t *sel, const float *scores, uint32_t T, uint32_t pos0,
        uint32_t top_k, uint32_t stride) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t seq_len = pos0 + t + 1u;
    if (seq_len <= top_k) return;
    int32_t *const dst = sel + (uint64_t)t * top_k;
    const float *const sc = scores + (uint64_t)t * stride;
    extern __shared__ __align__(16) uint32_t pick_smem[];
    uint2 *const cand = (uint2 *)pick_smem;
    uint32_t *const bits = pick_smem + M5_DSA_CAND * 2u;
#ifndef __HIP_PLATFORM_AMD__
    __shared__ uint32_t hist[2048];
#else
    uint32_t *const hist = bits;                             /* no longer read when the bits are cleared */
#endif
    __shared__ uint32_t sh_sum[32], sh_top, sh_n, sh_floor, sh_need;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5u, lmask = (1u << lane) - 1u;
    if (seq_len > M5_DSA_PICK_MAX || top_k > M5_DSA_CAND || blockDim.x != 1024u) { dsa_topk_full(dst, sc, seq_len, top_k, hist); return; }

    /* bins: 16 octaves, the last one two above the best of 4096 scores taken here and there */
    hist[tid] = 0u; hist[1024u + tid] = 0u;
    if (tid == 0) { sh_top = 0u; sh_n = 0u; }
    __syncthreads();
    uint32_t m = 0u;
#pragma unroll
    for (uint32_t i = 0; i < 4u; i++) { const uint32_t u = f32_to_ord(sc[(uint32_t)(((uint64_t)(4u * tid + i) * seq_len) >> 12)]); m = u > m ? u : m; }
#pragma unroll
    for (int o = 16; o; o >>= 1) { const uint32_t v = __shfl_xor_sync(0xffffffffu, m, o); m = v > m ? v : m; }
    if (lane == 0) atomicMax(&sh_top, m);
    __syncthreads();
    const uint32_t oct = sh_top >> 23, base = (oct > 0x100u + 14u ? oct - 14u : 0x100u) << 7;    /* in units of 2^16 */
    for (uint32_t j0 = 0; j0 < seq_len; j0 += 4096u) {
        uint32_t u[4];
#pragma unroll
        for (uint32_t k = 0; k < 4u; k++) { const uint32_t j = j0 + k * 1024u + tid; u[k] = j < seq_len ? f32_to_ord(sc[j]) >> 16 : 0u; }
#pragma unroll
        for (uint32_t k = 0; k < 4u; k++) if (u[k] > base) atomicAdd(&hist[u[k] - base < 2047u ? u[k] - base : 2047u], 1u);
    }
    __syncthreads();
    if (wid == 0) {                                         /* the bin of the threshold; lane l owns 64 descending bins */
        const uint32_t top = 2047u - 64u * lane;
        uint32_t s = 0u;
        for (uint32_t b = 0; b < 64u; b++) s += hist[top - b];
        uint32_t incl = s;
#pragma unroll
        for (uint32_t o = 1; o < 32u; o <<= 1) { const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
        const uint32_t excl = incl - s;
        if (lane == 31u && incl < top_k) sh_floor = 0u;
        if (excl < top_k && top_k <= incl) {
            uint32_t nd = top_k - excl;
            for (uint32_t b = 0; b < 64u; b++) {
                const uint32_t c = hist[top - b];
                if (c < nd) nd -= c;
                else { sh_floor = top - b < 2047u && top_k - nd + c <= M5_DSA_CAND ? (base + top - b) << 16 : 0u; sh_need = nd; break; }
            }
        }
    }
    __syncthreads();
    const uint32_t floor = sh_floor;
    if (!floor) { dsa_topk_full(dst, sc, seq_len, top_k, hist); return; }

    for (uint32_t j0 = 0; j0 < seq_len; j0 += 4096u) {
        uint32_t u[4];
#pragma unroll
        for (uint32_t k = 0; k < 4u; k++) { const uint32_t j = j0 + k * 1024u + tid; u[k] = j < seq_len ? f32_to_ord(sc[j]) : 0u; }
#pragma unroll
        for (uint32_t k = 0; k < 4u; k++) {
            const uint32_t b = __ballot_sync(0xffffffffu, u[k] >= floor);
            if (!b) continue;
            uint32_t at = 0u;
            if (lane == 0) at = atomicAdd(&sh_n, (uint32_t)__popc(b));
            at = __shfl_sync(0xffffffffu, at, 0) + __popc(b & lmask);
            if (u[k] >= floor) cand[at] = make_uint2(u[k], j0 + k * 1024u + tid);
        }
    }
    __syncthreads();
    const uint32_t n = sh_n;
    /* the threshold itself: the 16 bits below the bin, 11 then 5 */
    uint32_t prefix = floor;
#pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        const uint32_t shift = pass ? 0u : 5u, nb = pass ? 32u : 2048u, mask = pass ? ~31u : ~0xffffu;
        hist[tid] = 0u; hist[1024u + tid] = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < n; i += 1024u) if ((cand[i].x & mask) == prefix) atomicAdd(&hist[(cand[i].x >> shift) & (nb - 1u)], 1u);
        __syncthreads();
        if (tid == 0) {
            uint32_t nd = sh_need, b = nb - 1u;
            while (hist[b] < nd) nd -= hist[b--];
            sh_need = nd; sh_floor = prefix | b << shift;
        }
        __syncthreads();
        prefix = sh_floor;
    }
    /* by position: a bit for each kept score.  Above the threshold first, then equal to it */
    uint32_t G = 0u;
#pragma unroll
    for (int eq = 0; eq < 2; eq++) {
#pragma unroll
        for (uint32_t i = 0; i < 8u; i++) bits[tid * 8u + i] = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < n; i += 1024u) if (eq ? cand[i].x == prefix : cand[i].x > prefix) atomicOr(&bits[cand[i].y >> 5], 1u << (cand[i].y & 31u));
        __syncthreads();
        uint32_t c = 0u;
#pragma unroll
        for (uint32_t i = 0; i < 8u; i++) c += __popc(bits[tid * 8u + i]);
        uint32_t incl = c;
#pragma unroll
        for (uint32_t o = 1; o < 32u; o <<= 1) { const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
        if (lane == 31u) sh_sum[wid] = incl;
        __syncthreads();
        uint32_t at = G + incl - c;
        for (uint32_t w = 0; w < 32u; w++) { if (w < wid) at += sh_sum[w]; G += sh_sum[w]; }
#pragma unroll
        for (uint32_t i = 0; i < 8u; i++)
            for (uint32_t x = bits[tid * 8u + i]; x; x &= x - 1u, at++) if (at < top_k) dst[at] = (int32_t)((tid * 8u + i) * 32u + __ffs(x) - 1);
        __syncthreads();
    }
}

}  // namespace m5_gpu
