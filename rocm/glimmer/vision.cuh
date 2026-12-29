// gl_v_attn on a Radeon: heads.cuh with 96 values a head.
#pragma once
template <int ORD>
static __global__ void __launch_bounds__(256) gla_v_attn(const uint32_t *q, const uint32_t *kk, const uint32_t *vv, uint2 *out, const gl_vwork *work) {
    __shared__ __align__(16) gla_tiles m;
    typedef gla_heads<GL_VD, ORD> H;
    constexpr int N = H::NQ;
    const int tid = threadIdx.x, lane = tid & 31, h = blockIdx.x;
    const gl_vwork w = work[blockIdx.y];
    const int end = w.q0 + w.nq;
    const bool busy = (tid >> 5)*16 < w.nq;
    int row[N]; const uint32_t *src[N];
#pragma unroll
    for (int i = 0; i < N; ++i) { row[i] = w.q0 + (tid >> 5)*16 + H::query(lane, i); src[i] = q + ((int64_t)min(row[i], end - 1)*GL_VE + h*GL_VD)/2; }
    H x;
    x.start(lane, src);
    const int key = (tid & 127) >> 2, blk = tid & 3;
    const uint32_t *const from = tid >> 7 ? vv : kk;
    uint32_t raw[12];
    const auto fetch = [&](int k0) {
        const uint4 *p = (const uint4 *)from + ((int64_t)min(k0 + key, w.k1 - 1)*GL_VE + h*GL_VD)/8 + 3*blk;
#pragma unroll
        for (int i = 0; i < 3; ++i) { const uint4 v = p[i]; raw[4*i] = v.x; raw[4*i + 1] = v.y; raw[4*i + 2] = v.z; raw[4*i + 3] = v.w; }
    };
    fetch(w.k0);
#pragma unroll 1
    for (int k0 = w.k0; k0 < w.k1; k0 += GLA_KT) {
        __syncthreads();
        if (tid >> 7) gla_put_value(m, key, 24*blk, raw); else gla_put_key(m, key, 24*blk, raw);
        if (k0 + GLA_KT < w.k1) fetch(k0 + GLA_KT);
        __syncthreads();
        if (busy) x.tile(m, 0.10206207261596577f, [&](int, int k) { return k0 + k < w.k1; });      // 1/sqrt(96)
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        if (row[i] >= end) continue;            // the next rows can belong to another window
        const float inv = 1.0f/x.ss[i];
        uint2 *const p = out + ((int64_t)(row[i] >> 3)*(GL_VE/16) + h*(GL_VD/16))*32 + 4*(row[i] & 7);
#pragma unroll
        for (int j = 0; j < H::NO; ++j) {       // value d: k tile d/16, lane t = d%8/2, word d/8%2
            const int d = H::D ? 4*j + (lane & 3) : 16*(j >> 3) + 8*(lane >> 4) + (j & 7);
            ((half *)(p + (d >> 4)*32 + ((d & 7) >> 1)))[2*((d >> 3) & 1) + (d & 1)] = __float2half_rn(x.o[i][j]*inv);
        }
    }
}
