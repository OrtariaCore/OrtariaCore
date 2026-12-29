// The attention of the prompts of Qwen4 with the matrix instructions of RDNA3 and RDNA4: attention_pair and idx_score_mm of
// ds4_qwen4_cuda.cuh, on tiles of 16 x 16.  Same idea and same precision: a query and a weight are a half and a residual 4096 times
// smaller, a key or a value of 8 bits is rounded once to a half.  Not the same bits as on NVIDIA: the sums are made in another order.
// Included by that file, inside its namespace, and by the tests.  RDNA2 never launches these: its scalar kernels stay.
#pragma once
#if DS4_AMD_TILES
// 16 bytes as 16 halves, two in a word.  b + 128 is the mantissa of 1024.
__device__ __forceinline__ void widen(uint32_t (&o)[8], const int4 &w, __half d) {
    const __half2 dd = __floats2half2_rn(__half2float(d), __half2float(d)), less = __floats2half2_rn(1152.0f, 1152.0f);
    const uint32_t x[4] = {(uint32_t)w.x, (uint32_t)w.y, (uint32_t)w.z, (uint32_t)w.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t u = __builtin_amdgcn_perm(0x64646464u, x[i >> 1] ^ 0x80808080u, i & 1 ? 0x04030402u : 0x04010400u);
        __half2 h; memcpy(&h, &u, 4); h = __hmul2(__hsub2(h, less), dd); memcpy(&o[i], &h, 4);
    }
}
// what a lane gives of 16 halves that follow each other in the memory of the block, 16 bytes aligned
__device__ __forceinline__ void side_of(ds4_amd::side_f16 &s, const void *row, int lane) {
    const uint4 *const p = (const uint4 *)((const uint32_t *)row + ds4_amd::half_first(lane));
    uint4 u[ds4_amd::HALF_WORDS/4];
#pragma unroll
    for (int i = 0; i < ds4_amd::HALF_WORDS/4; ++i) u[i] = p[i];
    static_assert(sizeof u == sizeof s, "a side"); memcpy(&s, u, sizeof s);
}
#endif

// Arguments of attention_pair.  A block: a group of keys (its heads, 8 at most), two tokens, 16 rows; 32 keys a round.
template <bool LOW>
__global__ void __launch_bounds__(256) attention_tiles(float *out, const float *q, const float *gate,
        const __half *kc, const __half *vc, const unsigned *list, const unsigned *counts,
        unsigned H, unsigned Hkv, unsigned T, unsigned pos0, unsigned stride, bool sparse, float scale) {
#if DS4_AMD_TILES
    enum { PARTS = LOW ? 2 : 1, D = 256 };
    const unsigned tid = threadIdx.x, lane = tid & 31, warp = tid/32, kh = blockIdx.x, group = H/Hkv, qr = tid/16, col = tid%16, who = qr/8;
    const int t0 = (int)(2*blockIdx.y) - (int)(pos0 & 1);    // the first token, -1 or the second T: nobody
    const bool first = t0 >= 0, second = t0 + 1 < (int)T;
    const auto row_of = [&](unsigned r, uint64_t &at) {
        if (r%8 >= group || !(r/8 ? second : first)) return false;
        at = ((uint64_t)(t0 + (int)(r/8))*H + kh*group + r%8)*D; return true;
    };
    const unsigned last = pos0 + (unsigned)(second ? t0 + 1 : t0), n = sparse ? counts[blockIdx.y] : last + 1;
    union Line { __half key[32][264]; uint32_t value[256][20]; };       // a key a row; a number of the values a row, 32 keys
    union Scores { float part[4][16][32]; __half prob[2][16][40]; };
    __shared__ __align__(16) __half qv[PARTS][16][264];
    __shared__ __align__(16) Line kv;
    __shared__ __align__(16) Scores scores;
    __shared__ float qs[16], max_score[16], denom[16], correction[16];
    __shared__ uint8_t there[2][32];                         // of this round and of the next one: who reads the key
    const unsigned mine = tid/16, at = tid%16*16;            // 16 bytes of the keys 2*mine and 2*mine + 1
    const auto place = [&](unsigned j) {                     // no reader: no key
        if (j >= n) return 0u;
        if (sparse) return list[(uint64_t)blockIdx.y*2*stride + j];
        return j | (first && j <= pos0 + (unsigned)t0 ? (unsigned)PAIR_FIRST : 0u) | (second && j <= last ? (unsigned)PAIR_SECOND : 0u);
    };
    uint64_t from = 0;
    const bool row = row_of(qr, from);
    float mx = 0;
    if (row) for (unsigned d = col; d < D; d += 16) mx = fmaxf(mx, fabsf(q[from + d]*scale));
    for (unsigned off = 8; off; off /= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    const int ex = mx > 0 ? max(-120, min(120, (int)((__float_as_uint(mx) >> 23) & 255) - 127)) : 0;
    const float inv = ldexpf(1.0f, -ex);
    if (!col) { qs[qr] = ldexpf(1.0f, ex); max_score[qr] = -3e38f; denom[qr] = 0; }
    for (unsigned d = col; d < D; d += 16) {
        const float v = row ? q[from + d]*scale*inv : 0.0f;
        const __half h = __float2half_rn(v);
        qv[0][qr][d] = h;
        if (LOW) qv[PARTS - 1][qr][d] = __float2half_rn((v - __half2float(h))*4096.0f);
    }
    ds4_amd::tile_f32 result[2];
#pragma unroll
    for (int l = 0; l < 8; ++l) result[0].x[l] = result[1].x[l] = 0.0f;
    unsigned p[2] = {place(2*mine), place(2*mine + 1)};
    if (!at) { there[0][2*mine] = (uint8_t)(p[0] >> 30); there[0][2*mine + 1] = (uint8_t)(p[1] >> 30); }
    __syncthreads();
    for (unsigned j0 = 0; j0 < n; j0 += 32) {
        const uint8_t *const on = there[j0/32 & 1];
        int4 kw[2], vw[2]; __half kd[2], vd[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            kw[i] = vw[i] = make_int4(0, 0, 0, 0); kd[i] = vd[i] = __float2half_rn(0.0f);
            if (p[i] >> 30) {
                const uint64_t line = ((uint64_t)(p[i] & PAIR_AT)*Hkv + kh)*272;
                const char *const k = (const char *)kc + line, *const v = (const char *)vc + line;
                kd[i] = ((const __half *)k)[at/32]; kw[i] = *(const int4 *)(k + 16 + at);
                vd[i] = ((const __half *)v)[at/32]; vw[i] = *(const int4 *)(v + 16 + at);
            }
        }
        if (j0 + 32 < n) {
            uint8_t *const next = there[(j0/32 + 1) & 1];
#pragma unroll
            for (int i = 0; i < 2; ++i) { p[i] = place(j0 + 32 + 2*mine + i); if (!at) next[2*mine + i] = (uint8_t)(p[i] >> 30); }
        }
        uint32_t w[2][8];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            widen(w[i], kw[i], kd[i]);
            uint4 *const to = (uint4 *)&kv.key[2*mine + i][at];
            to[0] = make_uint4(w[i][0], w[i][1], w[i][2], w[i][3]); to[1] = make_uint4(w[i][4], w[i][5], w[i][6], w[i][7]);
        }
        __syncthreads();
        {                                                    // 16 keys and 64 of the 256 numbers a wave
            ds4_amd::tile_f32 s[PARTS];
#pragma unroll
            for (int x = 0; x < PARTS; ++x)
#pragma unroll
                for (int l = 0; l < 8; ++l) s[x].x[l] = 0.0f;
            const unsigned split = warp >> 1, key = (warp & 1)*16 + (lane & 15);
#pragma unroll
            for (unsigned k = 0; k < 64; k += 16) {
                ds4_amd::side_f16 a, b; side_of(b, &kv.key[key][split*64 + k], lane);
#pragma unroll
                for (int x = 0; x < PARTS; ++x) { side_of(a, &qv[x][lane & 15][split*64 + k], lane); ds4_amd::mma(s[x], a, b); }
            }
#pragma unroll
            for (int l = 0; l < 8; ++l) scores.part[split][ds4_amd::tile_row(l, lane)][key] = LOW ? s[0].x[l] + s[PARTS - 1].x[l]*0x1p-12f : s[0].x[l];
        }
        __syncthreads();
        float prob[2], peak = max_score[qr]; bool seen[2];
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned key = col + i*16;
            seen[i] = on[key] >> who & 1;
            prob[i] = seen[i] ? ((scores.part[0][qr][key] + scores.part[1][qr][key]) + (scores.part[2][qr][key] + scores.part[3][qr][key]))*qs[qr] : -3e38f;
            peak = fmaxf(peak, prob[i]);
        }
        for (unsigned off = 8; off; off /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, off));
        const float old = expf(max_score[qr] - peak);
        float total = 0;
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) { prob[i] = seen[i] ? expf(prob[i] - peak) : 0.0f; total += prob[i]; }
        for (unsigned off = 8; off; off /= 2) total += __shfl_xor_sync(0xffffffffu, total, off);
        __syncthreads();
        if (!col) { correction[qr] = old; max_score[qr] = peak; denom[qr] = denom[qr]*old + total; }
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const __half h = __float2half_rn(prob[i]);
            scores.prob[0][qr][col + i*16] = h;
            if (LOW) scores.prob[1][qr][col + i*16] = __float2half_rn((prob[i] - __half2float(h))*4096.0f);
        }
        widen(w[0], vw[0], vd[0]); widen(w[1], vw[1], vd[1]);
#pragma unroll
        for (int m = 0; m < 8; ++m) {                        // the two keys side by side
            kv.value[at + 2*m][mine] = (w[0][m] & 0xFFFFu) | w[1][m] << 16;
            kv.value[at + 2*m + 1][mine] = w[0][m] >> 16 | (w[1][m] & 0xFFFF0000u);
        }
        __syncthreads();
        {                                                    // 32 of the 256 numbers a wave
            ds4_amd::tile_f32 s[2][PARTS];
#pragma unroll
            for (int x = 0; x < PARTS; ++x)
#pragma unroll
                for (int l = 0; l < 8; ++l) s[0][x].x[l] = s[1][x].x[l] = 0.0f;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                ds4_amd::side_f16 a[PARTS], b;
#pragma unroll
                for (int x = 0; x < PARTS; ++x) side_of(a[x], &scores.prob[x][lane & 15][k*16], lane);
#pragma unroll
                for (int tile = 0; tile < 2; ++tile) {
                    side_of(b, &kv.value[warp*32 + tile*16 + (lane & 15)][k*8], lane);
#pragma unroll
                    for (int x = 0; x < PARTS; ++x) ds4_amd::mma(s[tile][x], a[x], b);
                }
            }
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float was = correction[ds4_amd::tile_row(l, lane)];
#pragma unroll
                for (int tile = 0; tile < 2; ++tile) result[tile].x[l] = result[tile].x[l]*was + (LOW ? s[tile][0].x[l] + s[tile][PARTS - 1].x[l]*0x1p-12f : s[tile][0].x[l]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int tile = 0; tile < 2; ++tile)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const unsigned r = ds4_amd::tile_row(l, lane), d = warp*32 + tile*16 + (lane & 15);
            uint64_t to;
            if (row_of(r, to)) out[to + d] = (denom[r] > 0 ? result[tile].x[l]/denom[r] : 0.0f)*sigmoid(gate[to + d]);
        }
#endif
}

// Arguments of idx_score_mm.  A block: 16 tokens, and 64 keys of 128 halves a round, 16 a wave.
__global__ void __launch_bounds__(128) idx_score_tiles(float *out, const float *q, const __half *key,
        unsigned T, unsigned N, unsigned H, unsigned pos0, unsigned ratio) {
#if DS4_AMD_TILES
    enum { D = 128 };
    const unsigned tid = threadIdx.x, lane = tid & 31, warp = tid/32, t0 = blockIdx.y*16;
    __shared__ __align__(16) __half qv[2][4][16][136], kv[64][136];
    __shared__ float qs[4][16];
    for (unsigned r = warp; r < 64; r += 4) {
        const unsigned h = r/16, row = r%16;
        const bool live = h < H && t0 + row < T;
        float v[4], mx = 0;
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) { v[i] = live ? q[((uint64_t)(t0 + row)*H + h)*D + lane*4 + i] : 0.0f; mx = fmaxf(mx, fabsf(v[i])); }
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const int e = mx > 0 ? max(-120, min(120, (int)((__float_as_uint(mx) >> 23) & 255) - 127)) : 0;
        const float inv = ldexpf(1.0f, -e);
        if (!lane) qs[h][row] = ldexpf(1.0f, e);
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const float x = v[i]*inv;
            const __half a = __float2half_rn(x);
            qv[0][h][row][lane*4 + i] = a; qv[1][h][row][lane*4 + i] = __float2half_rn((x - __half2float(a))*4096.0f);
        }
    }
    for (unsigned b0 = blockIdx.x*64; b0 < N; b0 += gridDim.x*64) {
        __syncthreads();                                     // the tile before is no longer read
        uint4 z[8];
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned r = i*8 + tid/16;
            z[i] = b0 + r < N ? *(const uint4 *)(key + (uint64_t)(b0 + r)*D + tid%16*8) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) *(uint4 *)&kv[i*8 + tid/16][tid%16*8] = z[i];
        __syncthreads();
        const unsigned b = b0 + warp*16 + (lane & 15);
        float score[8];
#pragma unroll
        for (int l = 0; l < 8; ++l) score[l] = 0.0f;
        for (unsigned h = 0; h < H; ++h) {
            ds4_amd::tile_f32 hi, lo;
#pragma unroll
            for (int l = 0; l < 8; ++l) hi.x[l] = lo.x[l] = 0.0f;
#pragma unroll
            for (unsigned k = 0; k < D; k += 16) {
                ds4_amd::side_f16 a, x, y; side_of(y, &kv[b - b0][k], lane);
                side_of(a, &qv[0][h][lane & 15][k], lane); side_of(x, &qv[1][h][lane & 15][k], lane);
                ds4_amd::mma(hi, a, y); ds4_amd::mma(lo, x, y);
            }
#pragma unroll
            for (int l = 0; l < 8; ++l) score[l] += fmaxf((hi.x[l] + lo.x[l]*0x1p-12f)*qs[h][ds4_amd::tile_row(l, lane)], 0.0f);
        }
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const unsigned t = t0 + ds4_amd::tile_row(l, lane);
            if (t < T && b < N) out[(uint64_t)t*N + b] = b >= (pos0 + t + 1)/ratio ? -3e38f : score[l];
        }
    }
#endif
}
