// gl_attn on a Radeon: the same work, blocks, ranges of keys and results as in cuda/glimmer/attention.cuh; heads.cuh multiplies.
#pragma once
#include "heads.cuh"

template <bool Q4, int NQ, int ORD>
static __global__ void __launch_bounds__(256) gla_attn(const gl_attn_args a) {
    __shared__ __align__(16) gla_tiles m;
    typedef gla_heads<128, ORD> H;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int RW = 16/NQ, BR = RW == 1 ? 8 : 16, N = H::NQ;
    const int row0 = blockIdx.x*BR, h = blockIdx.y, split = blockIdx.z, last = min(row0 + BR - 1, a.nrows - 1);
    const bool work = warp*RW < BR;
    const int pos0 = a.p->pos0, win = a.kv.window;
    int row[N], head[N], lo[N], hi[N]; uint32_t anc[N]; const uint32_t *src[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int q = H::query(lane, i);
        row[i] = min(row0 + warp*RW + q/NQ, a.nrows - 1); head[i] = h*NQ + q % NQ;
        const int qpos = pos0 + (a.decode ? a.p->depth[row[i]] : row[i]);
        lo[i] = win ? max(0, qpos - win + 1) : 0;
        hi[i] = a.decode ? pos0 - 1 : qpos;
        anc[i] = a.decode ? a.p->anc[row[i]] : 0;
        src[i] = a.q + ((int64_t)row[i]*GL_QDIM + head[i]*128)/2;
    }
    const int first = win ? max(0, pos0 + (a.decode ? 0 : row0) - win + 1) : 0, end = a.decode ? pos0 : pos0 + last + 1;
    const int kt0 = first/GLA_KT, nkt = (end + GLA_KT - 1)/GLA_KT - kt0, ntot = nkt + (a.decode ? 1 : 0);
    const int it0 = (int)((int64_t)ntot*split/a.nsplit), it1 = (int)((int64_t)ntot*(split + 1)/a.nsplit);
    H x;
    x.start(lane, src);

    // thread -> 32 values of one key or value vector
    const int isv = tid >> 7, key = (tid & 127) >> 2, blk = tid & 3;
    constexpr int bytes = Q4 ? GL_Q4V : GL_F16V;
    uint32_t raw[Q4 ? 5 : 16];
    const auto fetch = [&](int it) {
        const bool prov = it >= nkt;
        const char *base = prov ? (isv ? a.kv.pv : a.kv.pk) : (isv ? a.kv.v : a.kv.k);
        const int64_t cell = prov ? min(key, GL_ROWS - 1) : (((kt0 + it)*GLA_KT + key) & a.kv.mask);
        const char *s = base + (cell*a.kv.nkv + h)*bytes;
        if constexpr (Q4) {
            const uint32_t *b = (const uint32_t *)s + 5*blk;
#pragma unroll
            for (int i = 0; i < 5; ++i) raw[i] = b[i];
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) { const uint4 v = ((const uint4 *)s)[4*blk + i]; raw[4*i] = v.x; raw[4*i + 1] = v.y; raw[4*i + 2] = v.z; raw[4*i + 3] = v.w; }
        }
    };
    if (it0 < it1) fetch(it0);
#pragma unroll 1
    for (int it = it0; it < it1; ++it) {
        uint32_t v[16];
        if constexpr (Q4) {
            const float2 dm = gl_f2(raw[0]);
#pragma unroll
            for (int i = 0; i < 16; ++i) { const uint32_t w = raw[1 + (i >> 2)] >> (8*(i & 3)); v[i] = gl_h2(dm.x*(float)(w & 15) + dm.y, dm.x*(float)((w >> 4) & 15) + dm.y); }
        } else
#pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = raw[i];
        __syncthreads();
        if (isv) gla_put_value(m, key, 32*blk, v); else gla_put_key(m, key, 32*blk, v);
        if (it + 1 < it1) fetch(it + 1);
        __syncthreads();
        if (!work) continue;
        const bool prov = it >= nkt;
        const int p0 = prov ? 0 : (kt0 + it)*GLA_KT;
        x.tile(m, 0.08838834764831845f, [&](int i, int k) { const int kp = p0 + k; return bool(prov ? (kp < GL_ROWS) & (anc[i] >> (kp & 31)) : (kp >= lo[i]) & (kp <= hi[i])); });
    }
    if (!work || row0 + warp*RW >= a.nrows) return;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int64_t r = (int64_t)split*a.nrows + row[i];
        x.store(i, (half *)a.out + r*GL_QDIM + head[i]*128, x.ss[i] > 0.0f ? 1.0f/x.ss[i] : 0.0f);
        if (H::D ? (lane & 3) == 0 : lane < 16) a.ms[r*GL_NHEAD + head[i]] = make_float2(x.mx[i], x.ss[i]);
    }
}
