// The scores of the keys of NemoChonk's sparse attention with the matrix instructions of RDNA3 and RDNA4: dsa_scores_half_kernel of
// cuda/mistral5/dsa_half.cuh, same arguments.  A packed key is exact as a half and a query is rounded once, so the bound that
// dsa_near_kernel puts on the error of a score holds here too, and the same keys are chosen.
// Included by that file, inside its namespace.  RDNA2 never launches it.
#pragma once
#include "ds4_amd_tiles.cuh"

/* Tiles of 32 tokens x 64 keys: a wave takes 16 tokens and 16 keys. */
#define M5_DSH_T 32u
#define M5_DSH_K 64u
#define M5_DSH_SMEM (M5_DSH_T * 1024u + M5_DSH_K * 256u + M5_DSH_K * 4u + M5_DSH_T * 16u)
__global__ void __launch_bounds__(256) dsa_scores_half_kernel(float *scores, const float *qi, const float *wi,
        const uint8_t *idx_k, uint32_t T, uint32_t pos0, uint32_t stride) {
#if DS4_AMD_TILES
    const uint32_t t0 = blockIdx.y * M5_DSH_T;
    if (t0 >= T) return;
    const uint32_t nt = min(T - t0, M5_DSH_T), seq_max = pos0 + t0 + nt;
    extern __shared__ __align__(16) uint32_t half_smem[];
    uint32_t *const sq = half_smem;                              /* [token][head][64]: 128 halves */
    uint32_t *const sk = sq + M5_DSH_T * 256u;                   /* [key][64] */
    float *const ss = (float *)(sk + M5_DSH_K * 64u), *const sw = ss + M5_DSH_K;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    /* queries: a wave a head of a token, scaled by a power of two so that the largest value is in [2^13, 2^14) */
    for (uint32_t i = warp; i < M5_DSH_T * 4u; i += 8u) {
        const uint32_t tt = i >> 2, h = i & 3u;
        const float4 q = tt < nt ? ((const float4 *)qi)[(uint64_t)(t0 + tt) * 128u + h * 32u + lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float m = fmaxf(fmaxf(fabsf(q.x), fabsf(q.y)), fmaxf(fabsf(q.z), fabsf(q.w)));
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const uint32_t e = __float_as_uint(m) >> 23;            /* 0 for a query of zeros */
        const float up = e > 20u && e < 250u ? __uint_as_float((267u - e) << 23) : 0.0f, down = e > 20u && e < 250u ? __uint_as_float((e - 13u) << 23) : 0.0f;
        uint32_t *const o = sq + (i * 32u + lane) * 2u;
        const __half2 a = __floats2half2_rn(q.x * up, q.y * up), b = __floats2half2_rn(q.z * up, q.w * up);
        memcpy(o, &a, 4); memcpy(o + 1, &b, 4);
        if (lane == 0u) sw[i] = tt < nt ? wi[(uint64_t)(t0 + tt) * 4u + h] * down : 0.0f;
    }
    /* keys: 4 threads each, 2^8 times what m5_fp8_halves gives, so that none is under the normal halves */
    const uint32_t key = tid >> 2, tg = warp >> 2, kg = warp & 3u;
    uint32_t raw[8]; float rs = 0.0f;
    const auto fetch = [&](uint32_t j0) {
        const uint32_t j = j0 + key;
        const uint32_t *const r = (const uint32_t *)(idx_k + (uint64_t)(j < seq_max ? j : seq_max - 1u) * 132u);
#pragma unroll
        for (uint32_t i = 0; i < 8u; i++) raw[i] = r[(tid & 3u) * 8u + i];
        if ((tid & 3u) == 0u) rs = *(const float *)(r + 32);
    };
    const __half2 big = __floats2half2_rn(256.0f, 256.0f);
    uint32_t j0 = blockIdx.x * M5_DSH_K;
    if (j0 >= seq_max) return;
    fetch(j0);
    while (j0 < seq_max) {
        __syncthreads();
#pragma unroll
        for (uint32_t i = 0; i < 16u; i++) {
            const uint32_t u = m5_fp8_halves(raw[i >> 1] >> (i & 1u ? 16 : 0));
            __half2 h; memcpy(&h, &u, 4); h = __hmul2(h, big); memcpy(sk + (key * 4u + (tid & 3u)) * 16u + i, &h, 4);
        }
        if ((tid & 3u) == 0u) ss[key] = rs;
        const uint32_t next = j0 + gridDim.x * M5_DSH_K;
        if (next < seq_max) fetch(next);
        __syncthreads();
        float acc[8];
#pragma unroll
        for (int l = 0; l < 8; l++) acc[l] = 0.0f;
        const uint32_t at = kg * 16u + (lane & 15u), first = ds4_amd::half_first(lane);
#pragma unroll
        for (uint32_t h = 0; h < 4u; h++) {
            ds4_amd::tile_f32 c;
#pragma unroll
            for (int l = 0; l < 8; l++) c.x[l] = 0.0f;
            const uint32_t *const a = sq + ((tg * 16u + (lane & 15u)) * 4u + h) * 64u + first, *const b = sk + at * 64u + first;
#pragma unroll
            for (uint32_t s = 0; s < 64u; s += 8u) {
                uint4 x[ds4_amd::HALF_WORDS / 4], y[ds4_amd::HALF_WORDS / 4];
#pragma unroll
                for (int i = 0; i < ds4_amd::HALF_WORDS / 4; i++) { x[i] = ((const uint4 *)(a + s))[i]; y[i] = ((const uint4 *)(b + s))[i]; }
                ds4_amd::side_f16 u, v; memcpy(&u, x, sizeof u); memcpy(&v, y, sizeof v);
                ds4_amd::mma(c, u, v);
            }
#pragma unroll
            for (int l = 0; l < 8; l++) acc[l] = fmaf(sw[(tg * 16u + ds4_amd::tile_row(l, lane)) * 4u + h], fmaxf(c.x[l], 0.0f), acc[l]);
        }
        const uint32_t j = j0 + at;
#pragma unroll
        for (int l = 0; l < 8; l++) {
            const uint32_t tt = tg * 16u + ds4_amd::tile_row(l, lane);
            if (tt < nt && j < seq_max) scores[(uint64_t)(t0 + tt) * stride + j] = acc[l] * ss[at];
        }
        j0 = next;
    }
#endif
}
