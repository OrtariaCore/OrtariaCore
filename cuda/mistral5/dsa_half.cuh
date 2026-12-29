// The same choice of keys, with the scores made by the tensor cores.  Packed keys (e4m3) are exact as halves and only the
// queries are rounded, so the error of a score has a bound: dsa_near_kernel keeps what is above the threshold by more than
// that, drops what is below by more than that, and gives the few keys between the two their FP32 score, computed in the
// order of dsa_scores_wide_kernel.  Included after dsa.cuh.
#pragma once

namespace m5_gpu {

static __device__ float g_dsa_norm;                          /* at least the length of the longest key */

/* Four values of a key as two pairs of halves, without the scale (it is 2^8 too small for the reason above). */
__device__ __forceinline__ uint32_t m5_fp8_halves(uint32_t w) {
    const uint32_t x = (w & 0xffu) | ((w & 0xff00u) << 8);
    return ((x & 0x00800080u) << 8) | ((x & 0x007f007fu) << 7);
}

__global__ void __launch_bounds__(256) dsa_norm_kernel(const uint8_t *idx_k, uint32_t n) {
    float m = 0.0f;
    for (uint32_t j = blockIdx.x * 256u + threadIdx.x; j < n; j += gridDim.x * 256u) {
        const uint32_t *const r = (const uint32_t *)(idx_k + (uint64_t)j * 132u);
        float s = 0.0f;
#pragma unroll 8
        for (uint32_t c = 0; c < 32u; c++) {
            const uint32_t w = r[c];
#pragma unroll
            for (int i = 0; i < 4; i++) { const float v = m5_fp8_dq(w >> (8 * i) & 0xffu); s = fmaf(v, v, s); }
        }
        m = fmaxf(m, sqrtf(s) * fabsf(*(const float *)(r + 32)) * 256.0f);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31u) == 0u) atomicMax((int *)&g_dsa_norm, __float_as_int(m * 1.001f));
}

#ifndef __HIP_PLATFORM_AMD__
/* Tiles of 64 tokens x 64 keys: a warp takes 16 tokens and 32 keys, both laid out in the order its lanes load them. */
#define M5_DSH_T 64u
#define M5_DSH_K 64u
#define M5_DSH_SMEM (M5_DSH_T * 1024u + M5_DSH_K * 256u + M5_DSH_K * 4u + M5_DSH_T * 16u)
__global__ void __launch_bounds__(256, 1) dsa_scores_half_kernel(float *scores, const float *qi, const float *wi,
        const uint8_t *idx_k, uint32_t T, uint32_t pos0, uint32_t stride) {
    const uint32_t t0 = blockIdx.y * M5_DSH_T;
    if (t0 >= T) return;
    const uint32_t nt = min(T - t0, M5_DSH_T), seq_max = pos0 + t0 + nt;
    extern __shared__ __align__(16) uint32_t half_smem[];
    uint32_t *const sq = half_smem;                              /* [16 tokens][head][8 pairs][lane][4] */
    uint32_t *const sk = sq + M5_DSH_T * 256u;                   /* [16 keys][8 pairs][lane][4] */
    float *const ss = (float *)(sk + M5_DSH_K * 64u), *const sw = ss + M5_DSH_K;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    /* queries: a warp a head of a token, scaled by a power of two so that the largest value is in [2^13, 2^14) */
    for (uint32_t i = warp; i < M5_DSH_T * 4u; i += 8u) {
        const uint32_t tt = i >> 2, h = i & 3u;
        const float4 q = tt < nt ? ((const float4 *)qi)[(uint64_t)(t0 + tt) * 128u + h * 32u + lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float m = fmaxf(fmaxf(fabsf(q.x), fabsf(q.y)), fmaxf(fabsf(q.z), fabsf(q.w)));
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const uint32_t e = __float_as_uint(m) >> 23;            /* 0 for a query of zeros */
        const float up = e > 20u && e < 250u ? __uint_as_float((267u - e) << 23) : 0.0f, down = e > 20u && e < 250u ? __uint_as_float((e - 13u) << 23) : 0.0f;
        const uint32_t w[2] = { (uint32_t)__half_as_ushort(__float2half_rn(q.x * up)) | (uint32_t)__half_as_ushort(__float2half_rn(q.y * up)) << 16,
                                (uint32_t)__half_as_ushort(__float2half_rn(q.z * up)) | (uint32_t)__half_as_ushort(__float2half_rn(q.w * up)) << 16 };
#pragma unroll
        for (uint32_t c = 0; c < 2u; c++) {
            const uint32_t p = lane * 2u + c, seg = p >> 3, in = p & 7u, r = tt & 15u;
            sq[((((tt >> 4) * 4u + h) * 8u + seg) * 32u + (r & 7u) * 4u + (in & 3u)) * 4u + (r >> 3) + (in >> 2) * 2u] = w[c];
        }
        if (lane == 0u) sw[tt * 4u + h] = tt < nt ? wi[(uint64_t)(t0 + tt) * 4u + h] * down * 256.0f : 0.0f;
    }
    const uint32_t tg = warp >> 1, kg = warp & 1u, r0 = lane >> 2, m2 = (lane & 3u) * 2u;
    uint32_t raw[8]; float rs = 0.0f;
    const auto fetch = [&](uint32_t j0) {
        const uint32_t j = j0 + (tid >> 2);
        const uint32_t *const r = (const uint32_t *)(idx_k + (uint64_t)(j < seq_max ? j : seq_max - 1u) * 132u);
#pragma unroll
        for (uint32_t i = 0; i < 8u; i++) raw[i] = r[i * 4u + (tid & 3u)];
        if ((tid & 3u) == 0u) rs = *(const float *)(r + 32);
    };
    uint32_t j0 = blockIdx.x * M5_DSH_K;
    if (j0 >= seq_max) return;
    fetch(j0);
    while (j0 < seq_max) {
        const uint32_t key = tid >> 2;
        __syncthreads();
#pragma unroll
        for (uint32_t i = 0; i < 8u; i++) {
            const uint32_t at = (((key >> 4) * 8u + i) * 32u + (key & 7u) * 4u) * 4u + ((key >> 3) & 1u) * 2u, c = tid & 3u;
            sk[at + (c * 2u & 3u) * 4u + (c >> 1)] = m5_fp8_halves(raw[i]);
            sk[at + ((c * 2u + 1u) & 3u) * 4u + (c >> 1)] = m5_fp8_halves(raw[i] >> 16);
        }
        if ((tid & 3u) == 0u) ss[key] = rs;
        const uint32_t next = j0 + gridDim.x * M5_DSH_K;
        if (next < seq_max) fetch(next);
        __syncthreads();
        float acc[4][4] = {};
        const uint4 *a = (const uint4 *)sq + tg * 1024u + lane;
        const uint4 *const b = (const uint4 *)sk + kg * 512u + lane;
#pragma unroll
        for (uint32_t h = 0; h < 4u; h++) {
            float c[4][4] = {};
#pragma unroll
            for (uint32_t s = 0; s < 8u; s++, a += 32) {
                const uint4 x = *a;
#pragma unroll
                for (uint32_t p = 0; p < 2u; p++) {
                    const uint4 y = b[(p * 8u + s) * 32u];
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(c[p * 2u][0]), "+f"(c[p * 2u][1]), "+f"(c[p * 2u][2]), "+f"(c[p * 2u][3]) : "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w), "r"(y.x), "r"(y.y));
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(c[p * 2u + 1u][0]), "+f"(c[p * 2u + 1u][1]), "+f"(c[p * 2u + 1u][2]), "+f"(c[p * 2u + 1u][3]) : "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w), "r"(y.z), "r"(y.w));
                }
            }
            const float w0 = sw[(tg * 16u + r0) * 4u + h], w1 = sw[(tg * 16u + r0 + 8u) * 4u + h];
#pragma unroll
            for (uint32_t k = 0; k < 4u; k++) {
                acc[k][0] = fmaf(w0, fmaxf(c[k][0], 0.0f), acc[k][0]); acc[k][1] = fmaf(w0, fmaxf(c[k][1], 0.0f), acc[k][1]);
                acc[k][2] = fmaf(w1, fmaxf(c[k][2], 0.0f), acc[k][2]); acc[k][3] = fmaf(w1, fmaxf(c[k][3], 0.0f), acc[k][3]);
            }
        }
#pragma unroll
        for (uint32_t k = 0; k < 4u; k++) {
            const uint32_t at = kg * 32u + k * 8u + m2, j = j0 + at;
            const float2 s = *(const float2 *)(ss + at);
#pragma unroll
            for (uint32_t i = 0; i < 2u; i++) {
                const uint32_t tt = tg * 16u + r0 + i * 8u;
                float *const o = scores + (uint64_t)(t0 + tt) * stride + j;
                if (tt < nt && j < seq_max) o[0] = acc[k][i * 2u] * s.x;
                if (tt < nt && j + 1u < seq_max) o[1] = acc[k][i * 2u + 1u] * s.y;
            }
        }
        j0 = next;
    }
}

#else
#include "../../rocm/m5_dsa_amd.cuh"
#endif

/* One FP32 score as dsa_scores_wide_kernel makes it, by the 4 lanes of a group: the head is lane % 4. */
__device__ __forceinline__ float dsa_exact(const float *q, const float *w, const void *idx_k, uint32_t j, uint32_t h) {
    float dp = 0.0f;
#pragma unroll 8
    for (uint32_t c = 0; c < 32u; c++) {
        const float4 x = ((const float4 *)q)[h * 32u + c], y = m5_idxk_ld4<1>(idx_k, j, c);
        dp = fmaf(x.x, y.x, dp); dp = fmaf(x.y, y.y, dp); dp = fmaf(x.z, y.z, dp); dp = fmaf(x.w, y.w, dp);
    }
    const float d1 = __shfl_down_sync(0xffffffffu, dp, 1), d2 = __shfl_down_sync(0xffffffffu, dp, 2), d3 = __shfl_down_sync(0xffffffffu, dp, 3);
    float s = 0.0f;
    if (dp > 0.0f) s = fmaf(w[0], dp, s);
    if (d1 > 0.0f) s = fmaf(w[1], d1, s);
    if (d2 > 0.0f) s = fmaf(w[2], d2, s);
    if (d3 > 0.0f) s = fmaf(w[3], d3, s);
    return s;                                               /* right on lane 0 of the group */
}

#ifndef __HIP_PLATFORM_AMD__
#define M5_NEAR_CAND 3072u
#else
#define M5_NEAR_CAND 3008u                           /* 64 KiB a block, no more */
#endif
#define M5_NEAR_MIN 8192u                            /* keys: under that, the FP32 kernels are as fast */
#define M5_NEAR_SMEM (M5_NEAR_CAND * 8u + 8192u * 4u)
__global__ void __launch_bounds__(1024) dsa_near_kernel(int32_t *sel, float *scores, const float *qi, const float *wi, const uint8_t *idx_k,
        uint32_t T, uint32_t pos0, uint32_t top_k, uint32_t stride) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t seq_len = pos0 + t + 1u;
    if (seq_len <= top_k) return;
    int32_t *const dst = sel + (uint64_t)t * top_k;
    float *const sc = scores + (uint64_t)t * stride;
    const float *const q = qi + (uint64_t)t * 512u, *const w = wi + (uint64_t)t * 4u;
    extern __shared__ __align__(16) uint32_t near_smem[];
    uint2 *const cand = (uint2 *)near_smem;
    uint32_t *const bits = near_smem + M5_NEAR_CAND * 2u;
    __shared__ uint32_t hist[2048], sh_sum[32], sh_top, sh_low, sh_n, sh_sure, sh_bin, sh_need;
    __shared__ float sh_err[4];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5u, lmask = (1u << lane) - 1u;

    hist[tid] = 0u; hist[1024u + tid] = 0u;
#pragma unroll
    for (uint32_t i = 0; i < 8u; i++) bits[tid * 8u + i] = 0u;
    if (tid == 0) { sh_top = 0u; sh_low = 0u; sh_n = 0u; sh_sure = 0u; sh_bin = 0u; sh_need = 0u; }
    /* the error of a score: 2^-11 for the queries, and 2^-14 for the additions, of the longest query times the longest key */
    if (wid < 4u) {
        const float4 x = ((const float4 *)q)[wid * 32u + lane];
        float s = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0u) sh_err[wid] = sqrtf(s) * fabsf(w[wid]) * g_dsa_norm * 5.6e-4f;
    }
    /* where the need-th best falls among 2048 bins, ~0 when there are not that many; lane l of warp 0 owns 64 descending bins */
    const auto locate = [&](uint32_t need) {
        if (wid) return;
        const uint32_t top = 2047u - 64u * lane;
        uint32_t s = 0u;
        for (uint32_t b = 0; b < 64u; b++) s += hist[top - b];
        uint32_t incl = s;
#pragma unroll
        for (uint32_t o = 1; o < 32u; o <<= 1) { const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
        const uint32_t excl = incl - s;
        if (lane == 31u && incl < need) sh_bin = ~0u;
        if (excl < need && need <= incl) {
            uint32_t nd = need - excl, b = 0u;
            while (hist[top - b] < nd) nd -= hist[top - b++];
            sh_bin = top - b;
        }
    };
    /* 4096 scores taken here and there tell where to look for the threshold; the next histogram tells if they were right */
    float some[4], top = -3.4e38f, low = 3.4e38f;
#pragma unroll
    for (uint32_t i = 0; i < 4u; i++) { some[i] = sc[(uint32_t)(((uint64_t)(4u * tid + i) * seq_len) >> 12)]; top = fmaxf(top, some[i]); low = fminf(low, some[i]); }
#pragma unroll
    for (int o = 16; o; o >>= 1) { top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o)); low = fminf(low, __shfl_xor_sync(0xffffffffu, low, o)); }
    __syncthreads();
    if (lane == 0) { atomicMax(&sh_top, f32_to_ord(top)); atomicMax(&sh_low, ~f32_to_ord(low)); }
    __syncthreads();
    const auto value = [](uint32_t u) { return __uint_as_float(u & 0x80000000u ? u ^ 0x80000000u : ~u); };
    top = value(sh_top); low = value(~sh_low);
    const float err = (sh_err[0] + sh_err[1] + sh_err[2] + sh_err[3]) * 2.0f + 1e-5f * (fabsf(top) + fabsf(low));
    float from = low, bins = 2047.0f / (top - low + 1e-20f);
#pragma unroll
    for (uint32_t i = 0; i < 4u; i++) atomicAdd(&hist[max(0, min(2047, (int)((some[i] - from) * bins)))], 1u);
    __syncthreads();
    const float rank = 4096.0f * (float)top_k / (float)seq_len;
    locate((uint32_t)(rank + 6.0f * sqrtf(rank) + 8.0f));
    __syncthreads();
    if (sh_bin != ~0u) from = low + (float)sh_bin / bins;
    uint32_t bin = ~0u;
    for (int tries = 0; tries < 2 && bin == ~0u; tries++) {
        if (tries) from = low;
        bins = 2047.0f / (top - from + 1e-20f);
        hist[tid] = 0u; hist[1024u + tid] = 0u;
        __syncthreads();
        for (uint32_t j0 = 0; j0 < seq_len; j0 += 4096u) {
            float v[4];
#pragma unroll
            for (uint32_t k = 0; k < 4u; k++) { const uint32_t j = j0 + k * 1024u + tid; v[k] = j < seq_len ? sc[j] : -3.4e38f; }
#pragma unroll
            for (uint32_t k = 0; k < 4u; k++) if (v[k] >= from) atomicAdd(&hist[min(2047, (int)((v[k] - from) * bins))], 1u);
        }
        __syncthreads();
        locate(top_k);
        __syncthreads();
        bin = sh_bin;
        __syncthreads();
    }
    const float lo = from + (float)bin / bins - err, hi = bin < 2047u ? from + (float)(bin + 1u) / bins + err : 3.4e38f;
    uint32_t n = 0u;
    if (bin != ~0u) {
        for (uint32_t j0 = 0; j0 < seq_len; j0 += 4096u) {
            float v[4];
#pragma unroll
            for (uint32_t k = 0; k < 4u; k++) { const uint32_t j = j0 + k * 1024u + tid; v[k] = j < seq_len ? sc[j] : -3.4e38f; }
#pragma unroll
            for (uint32_t k = 0; k < 4u; k++) {
                const uint32_t in = __ballot_sync(0xffffffffu, v[k] > hi), b = __ballot_sync(0xffffffffu, v[k] >= lo && v[k] <= hi);
                if (!(in | b)) continue;
                if (lane == 0 && in) { bits[(j0 + k * 1024u + tid) >> 5] = in; atomicAdd(&sh_sure, (uint32_t)__popc(in)); }
                if (!b) continue;
                uint32_t at = 0u;
                if (lane == 0) at = atomicAdd(&sh_n, (uint32_t)__popc(b));
                at = __shfl_sync(0xffffffffu, at, 0) + __popc(b & lmask);
                if ((b >> lane & 1u) && at < M5_NEAR_CAND) cand[at].y = j0 + k * 1024u + tid;
            }
        }
        __syncthreads();
        n = sh_n;
        if (tid == 0) sh_need = sh_sure < top_k && sh_sure + n >= top_k ? top_k - sh_sure : 0u;
        __syncthreads();
    }
    if (!sh_need || n > M5_NEAR_CAND) {                      /* too many near the threshold: every score again, then the usual choice */
        for (uint32_t j = tid >> 2; j < ((seq_len + 255u) & ~255u); j += 256u) {
            const float s = dsa_exact(q, w, idx_k, j < seq_len ? j : 0u, tid & 3u);
            if ((tid & 3u) == 0u && j < seq_len) sc[j] = s;
        }
        __syncthreads();
        dsa_topk_full(dst, sc, seq_len, top_k, hist);
        return;
    }
    for (uint32_t i0 = 0; i0 < n; i0 += 256u) {
        const uint32_t i = i0 + (tid >> 2);
        const float s = dsa_exact(q, w, idx_k, i < n ? cand[i].y : 0u, tid & 3u);
        if ((tid & 3u) == 0u && i < n) cand[i].x = f32_to_ord(s);
    }
    /* the exact threshold, 11 + 11 + 10 bits */
    uint32_t prefix = 0u;
#pragma unroll
    for (int pass = 0; pass < 3; pass++) {
        const uint32_t shift = pass == 0 ? 21u : pass == 1 ? 10u : 0u, nb = pass == 2 ? 1024u : 2048u, mask = pass == 0 ? 0u : pass == 1 ? ~0u << 21 : ~0u << 10;
        __syncthreads();
        hist[tid] = 0u; hist[1024u + tid] = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < n; i += 1024u) if ((cand[i].x & mask) == prefix) atomicAdd(&hist[(cand[i].x >> shift) & (nb - 1u)], 1u);
        __syncthreads();
        if (wid == 0) {
            const uint32_t top = nb - 1u - (nb >> 5) * lane, need = sh_need;
            uint32_t s = 0u;
            for (uint32_t b = 0; b < nb >> 5; b++) s += hist[top - b];
            uint32_t incl = s;
#pragma unroll
            for (uint32_t o = 1; o < 32u; o <<= 1) { const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
            const uint32_t excl = incl - s;
            if (excl < need && need <= incl) {
                uint32_t nd = need - excl;
                for (uint32_t b = 0; b < nb >> 5; b++) {
                    const uint32_t c = hist[top - b];
                    if (c < nd) nd -= c;
                    else { sh_bin = prefix | (top - b) << shift; hist[0] = nd; break; }
                }
            }
        }
        __syncthreads();
        prefix = sh_bin;
        if (tid == 0) sh_need = hist[0];
    }
    /* by position: a bit for each kept score.  Above the threshold first, then equal to it */
    uint32_t G = 0u;
#pragma unroll
    for (int eq = 0; eq < 2; eq++) {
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
        for (uint32_t v = 0; v < 32u; v++) { if (v < wid) at += sh_sum[v]; G += sh_sum[v]; }
#pragma unroll
        for (uint32_t i = 0; i < 8u; i++) {
            for (uint32_t x = bits[tid * 8u + i]; x; x &= x - 1u, at++) if (at < top_k) dst[at] = (int32_t)((tid * 8u + i) * 32u + __ffs(x) - 1);
            bits[tid * 8u + i] = 0u;
        }
    }
}

}  // namespace m5_gpu
