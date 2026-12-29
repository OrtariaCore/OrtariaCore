// The attention of NemoChonk with the matrix instructions of RDNA3 and RDNA4: attn_mqa_prefill_tc_kernel and
// attn_mqa_dec_splitk_tc_kernel of ds4_mistral5_cuda.cuh, same arguments and same blocks, on tiles of 16 x 16.
// 16 heads read one line of keys and values, 32 of them a round.  A query is rounded once to a half, and a packed key or value is
// exact as a half; the scale of a value goes with its probability, that is rounded once.  Not the same bits as on NVIDIA.
// Included by that file, inside its namespace, and by the tests.  RDNA2 never launches these: its scalar kernels stay.
#pragma once
#if DS4_AMD_TILES
// what a lane gives of 16 halves that follow each other in the memory of the block, 16 bytes aligned
__device__ __forceinline__ void m5_side(ds4_amd::side_f16 &s, const void *row, int lane) {
    const uint4 *const p = (const uint4 *)((const uint32_t *)row + ds4_amd::half_first(lane));
    uint4 u[ds4_amd::HALF_WORDS/4];
#pragma unroll
    for (int i = 0; i < ds4_amd::HALF_WORDS/4; ++i) u[i] = p[i];
    static_assert(sizeof u == sizeof s, "a side"); memcpy(&s, u, sizeof s);
}
__device__ __forceinline__ uint32_t m5_two(float a, float b) { const __half2 h = __floats2half2_rn(a, b); uint32_t u; memcpy(&u, &h, 4); return u; }
// 32 numbers of a line as halves, two in a word.  e4m3 is read with the exponent of a half, 2^8 too small, and brought back: the
// smallest ones would be under what the matrix instructions may keep.  m5_line_unit: what is left of the scale of the line.
__device__ __forceinline__ void m5_line(uint32_t (&o)[16], const uint32_t (&raw)[8], const uint8_t *) {
    const __half2 up = __floats2half2_rn(256.0f, 256.0f);
#pragma unroll
    for (int i = 0; i < 16; ++i) { const uint32_t u = m5_fp8_halves(raw[i >> 1] >> (i & 1 ? 16 : 0)); __half2 h; memcpy(&h, &u, 4); h = __hmul2(h, up); memcpy(&o[i], &h, 4); }
}
__device__ __forceinline__ void m5_line(uint32_t (&o)[16], const uint32_t (&raw)[8], const int8_t *) {
#pragma unroll
    for (int i = 0; i < 16; ++i) { const uint32_t u = raw[i >> 1] >> (i & 1 ? 16 : 0); o[i] = m5_two((float)(int8_t)(u & 0xffu), (float)(int8_t)(u >> 8 & 0xffu)); }
}
__device__ __forceinline__ void m5_line(uint32_t (&o)[16], const uint32_t (&raw)[16], const __half *) {
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = raw[i];
}
__device__ __forceinline__ void m5_line(uint32_t (&o)[16], const uint32_t (&raw)[32], const float *) {
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = m5_two(__uint_as_float(raw[2*i]), __uint_as_float(raw[2*i + 1]));
}
__device__ __forceinline__ float m5_line_unit(const uint8_t *) { return 1.0f/256.0f; }
template <typename KVT> __device__ __forceinline__ float m5_line_unit(const KVT *) { return 1.0f; }

// The keys c0 .. c0 + 31, then those `step` further, up to n_iter.  Leaves the sums that are not divided yet: result[tile][8] of
// the columns warp*64 + tile*16 + lane%16, and of the heads warp*4 .. warp*4 + 3 the largest score and the sum of exp(score - it).
template <typename KVT>
__device__ __forceinline__ void m5_attend(ds4_amd::tile_f32 (&result)[4], float (&m_run)[4], float (&l_run)[4], const float *__restrict__ qt,
        const KVT *__restrict__ kv_k, const KVT *__restrict__ kv_v, const int32_t *__restrict__ sel_t, uint32_t c0, uint32_t step, uint32_t n_iter, uint32_t seq_len) {
    enum { D = 256, RAW = 8*sizeof(KVT) };                   // words of 32 numbers
    union Line { __half key[32][264]; uint32_t value[256][20]; };       // a key a row; a number of the values a row, 32 keys
    union Scores { float part[2][16][32]; __half prob[16][40]; };
    __shared__ __align__(16) __half qv[16][264];
    __shared__ __align__(16) Line kv;
    __shared__ __align__(16) Scores scores;
    __shared__ float qs[16], ks[32], vs[32], rescale[16];
    __shared__ int32_t there[32];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, row = m5_kv_row<KVT>(D, 1u);
    // the queries: 8 threads a head, by a power of two that brings the largest value to 1 .. 2
    {
        const uint32_t h = tid >> 3, d = (tid & 7u)*32u;
        float v[32], mx = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) { v[i] = qt[h*D + d + i]*0.0625f; mx = fmaxf(mx, fabsf(v[i])); }       // 1/sqrt(256)
#pragma unroll
        for (int o = 4; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const int ex = min(max((int)(__float_as_uint(mx) >> 23 & 255u), 8), 246);
        const float inv = __uint_as_float((uint32_t)(254 - ex) << 23);
        if (!(tid & 7u)) qs[h] = __uint_as_float((uint32_t)ex << 23);
        uint32_t *const o = (uint32_t *)&qv[h][d];
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = m5_two(v[2*i]*inv, v[2*i + 1]*inv);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        m_run[i] = -3.4e38f; l_run[i] = 0.0f;
#pragma unroll
        for (int l = 0; l < 8; ++l) result[i].x[l] = 0.0f;
    }
    const uint32_t mine = tid >> 3, at = (tid & 7u)*32u;     // 32 numbers of the lines 2*mine and 2*mine + 1
    for (; c0 < n_iter; c0 += step) {
        int32_t p[2]; uint32_t rk[2][RAW], rv[2][RAW];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t it = c0 + 2u*mine + i;
            p[i] = it < n_iter ? sel_t ? sel_t[it] : (int32_t)it : -1;
            if (p[i] >= 0 && (uint32_t)p[i] >= seq_len) p[i] = -1;
            const uint64_t line = (uint64_t)(p[i] < 0 ? 0 : p[i])*row;
            const uint32_t *const k = (const uint32_t *)(kv_k + line + at), *const v = (const uint32_t *)(kv_v + line + at);
#pragma unroll
            for (int w = 0; w < RAW; ++w) { rk[i][w] = k[w]; rv[i][w] = v[w]; }
            if (!at) {
                there[2*mine + i] = p[i];
                ks[2*mine + i] = p[i] < 0 ? 0.0f : m5_kv_rs<KVT>(kv_k, p[i], row, D, 0u)*m5_line_unit(kv_k);
                vs[2*mine + i] = p[i] < 0 ? 0.0f : m5_kv_rs<KVT>(kv_v, p[i], row, D, 0u)*m5_line_unit(kv_v);
            }
        }
        uint32_t w[2][16];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            m5_line(w[i], rk[i], (const KVT *)nullptr);
            uint32_t *const to = (uint32_t *)&kv.key[2*mine + i][at];
#pragma unroll
            for (int j = 0; j < 16; ++j) to[j] = w[i][j];
        }
        __syncthreads();
        {                                                    // 16 keys and half of the 256 numbers a wave
            ds4_amd::tile_f32 s;
#pragma unroll
            for (int l = 0; l < 8; ++l) s.x[l] = 0.0f;
            const uint32_t half = warp >> 1, key = (warp & 1u)*16u + (lane & 15u);
#pragma unroll
            for (uint32_t k = 0; k < 128u; k += 16u) {
                ds4_amd::side_f16 a, b; m5_side(a, &qv[lane & 15u][half*128u + k], lane); m5_side(b, &kv.key[key][half*128u + k], lane);
                ds4_amd::mma(s, a, b);
            }
#pragma unroll
            for (int l = 0; l < 8; ++l) scores.part[half][ds4_amd::tile_row(l, lane)][key] = s.x[l];
        }
        __syncthreads();
        // a wave has 4 heads, a lane a key
        const bool valid = there[lane] >= 0;
        float s[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { const uint32_t h = warp*4u + i; s[i] = valid ? (scores.part[0][h][lane] + scores.part[1][h][lane])*ks[lane]*qs[h] : -3.4e38f; }
        // the largest scale of the values of the round, by a power of two near 2^14: no probability that counts is lost in a half
        float vm = fabsf(vs[lane]);
#pragma unroll
        for (int o = 16; o; o >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, o));
        const int ve = min(max((int)(__float_as_uint(vm) >> 23 & 255u), 16), 240);
        const float unit = __uint_as_float((uint32_t)(254 - ve + 14) << 23), back = __uint_as_float((uint32_t)(ve - 14) << 23);
        float prob[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float peak = s[i];
#pragma unroll
            for (int o = 16; o; o >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, o));
            const float now = fmaxf(m_run[i], peak), old = now > -3.0e37f ? expf(m_run[i] - now) : 0.0f;
            prob[i] = valid && now > -3.0e37f ? expf(s[i] - now) : 0.0f;
            float total = prob[i];
#pragma unroll
            for (int o = 16; o; o >>= 1) total += __shfl_xor_sync(0xffffffffu, total, o);
            m_run[i] = now; l_run[i] = l_run[i]*old + total;
            if (!lane) rescale[warp*4u + i] = old;
        }
        __syncthreads();                                     // scores.prob takes the place of scores.part
#pragma unroll
        for (int i = 0; i < 4; ++i) scores.prob[warp*4u + i][lane] = __float2half_rn(prob[i]*(vs[lane]*unit));
        m5_line(w[0], rv[0], (const KVT *)nullptr); m5_line(w[1], rv[1], (const KVT *)nullptr);
#pragma unroll
        for (int j = 0; j < 16; ++j) {                       // the two keys side by side
            const uint32_t x = p[0] < 0 ? 0u : w[0][j], y = p[1] < 0 ? 0u : w[1][j];
            kv.value[at + 2*j][mine] = (x & 0xFFFFu) | y << 16;
            kv.value[at + 2*j + 1][mine] = x >> 16 | (y & 0xFFFF0000u);
        }
        __syncthreads();
        {                                                    // 64 of the 256 numbers a wave
            ds4_amd::tile_f32 o[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int l = 0; l < 8; ++l) o[i].x[l] = 0.0f;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                ds4_amd::side_f16 a, b; m5_side(a, &scores.prob[lane & 15u][k*16], lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) { m5_side(b, &kv.value[warp*64u + i*16 + (lane & 15u)][k*8], lane); ds4_amd::mma(o[i], a, b); }
            }
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float was = rescale[ds4_amd::tile_row(l, lane)];
#pragma unroll
                for (int i = 0; i < 4; ++i) result[i].x[l] = result[i].x[l]*was + o[i].x[l]*back;
            }
        }
        __syncthreads();
    }
}
#endif

// A block: a token.
template <typename KVT>
__global__ void __launch_bounds__(128) attn_mqa_prefill_tc_kernel(float *__restrict__ out, const float *__restrict__ q,
        const KVT *__restrict__ kv_k, const KVT *__restrict__ kv_v, const int32_t *__restrict__ sel,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0, uint32_t dsa_top_k) {
#if DS4_AMD_TILES
    const uint32_t t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    if (t >= T) return;
    const uint32_t seq_len = (d_pos0 ? *d_pos0 : pos0_arg) + t + 1u;
    const bool sparse = sel && seq_len > dsa_top_k;
    ds4_amd::tile_f32 r[4]; float m[4], l_run[4];
    __shared__ float total[16];
    m5_attend(r, m, l_run, q + (uint64_t)t*4096u, kv_k, kv_v, sparse ? sel + (uint64_t)t*dsa_top_k : nullptr, 0u, 32u, sparse ? dsa_top_k : seq_len, seq_len);
#pragma unroll
    for (int i = 0; i < 4; ++i) if (!lane) total[warp*4u + i] = l_run[i];
    __syncthreads();
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const uint32_t h = ds4_amd::tile_row(l, lane);
        const float inv = total[h] > 0.0f ? 1.0f/total[h] : 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) out[((uint64_t)t*16u + h)*256u + warp*64u + i*16 + (lane & 15u)] = r[i].x[l]*inv;
    }
#endif
}

// A block: one part in M5_ATTN_DEC_SPLIT of the keys of a token; attn_mqa_dec_reduce_kernel puts the parts together.  What it
// computes does not depend on the number of tokens: the check of a draft gives the bits of the plain decoding.
template <typename KVT>
__global__ void __launch_bounds__(128) attn_mqa_dec_splitk_tc_kernel(float *__restrict__ part_o, float *__restrict__ part_ml, const float *__restrict__ q,
        const KVT *__restrict__ kv_k, const KVT *__restrict__ kv_v, const int32_t *__restrict__ sel,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0, uint32_t dsa_top_k) {
#if DS4_AMD_TILES
    const uint32_t split = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (t >= T || split >= M5_ATTN_DEC_SPLIT) return;
    const uint32_t seq_len = (d_pos0 ? *d_pos0 : pos0_arg) + t + 1u;
    const bool sparse = sel && seq_len > dsa_top_k;
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    const uint64_t part = ((uint64_t)t*M5_ATTN_DEC_SPLIT + split)*16u;
    if (split*32u >= n_iter) {
        if (tid < 16u) { part_ml[(part + tid)*2u] = -3.4e38f; part_ml[(part + tid)*2u + 1u] = 0.0f; }
        return;
    }
    ds4_amd::tile_f32 r[4]; float m[4], l_run[4];
    m5_attend(r, m, l_run, q + (uint64_t)t*4096u, kv_k, kv_v, sparse ? sel + (uint64_t)t*dsa_top_k : nullptr, split*32u, M5_ATTN_DEC_SPLIT*32u, n_iter, seq_len);
#pragma unroll
    for (int i = 0; i < 4; ++i) if (!lane) { part_ml[(part + warp*4u + i)*2u] = m[i]; part_ml[(part + warp*4u + i)*2u + 1u] = l_run[i]; }
#pragma unroll
    for (int l = 0; l < 8; ++l)
#pragma unroll
        for (int i = 0; i < 4; ++i) part_o[(part + ds4_amd::tile_row(l, lane))*256u + warp*64u + i*16 + (lane & 15u)] = r[i].x[l];
#endif
}
