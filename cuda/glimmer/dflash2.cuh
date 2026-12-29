// DFlash2 draft: 16-position block with grouped dynamic convolutions and a pairwise candidate selector.
// Written from the model definition (GGUF tensors and the graph of our llama.cpp branch).
#pragma once
#include "attention.cuh"

#define GL_DNKV  8
#define GL_DYN   1664               // 2 sides x 2 taps x 416 groups
#define GL_RANK  256

// ---- BF16 matrices: fragments of 16 rows x 16 columns, uint4 per lane {row g, g+8 : k 2t.. ; row g, g+8 : k 8+2t..} ----
static __global__ void gl_pack_bf16(const uint32_t *x, uint4 *o, int ncols) {
    const int l = threadIdx.x & 31, g = l >> 2, t = l & 3, tile = blockIdx.x, nk = ncols/16;
    for (int k = threadIdx.x >> 5; k < nk; k += blockDim.x >> 5) {
        const uint32_t *r0 = x + ((int64_t)(tile*16 + g)*ncols + k*16)/2, *r1 = r0 + (int64_t)8*ncols/2;
        o[((int64_t)tile*nk + k)*32 + l] = make_uint4(r0[t], r1[t], r0[4 + t], r1[4 + t]);
    }
}
static __device__ __forceinline__ uint32_t gl_bf2(float a, float b) {        // round to nearest even
    const auto r = [](float f) { const uint32_t u = (uint32_t)__float_as_int(f); return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16; };
    return r(a) | (r(b) << 16);
}
// 16 columns: uint2 b[k tile][2][32].  Lane l of a unit of 256 values holds values 8l .. 8l+7 of column col.
static __device__ __forceinline__ void gl_store_bf16(const float (&v)[8], uint2 *b, int unit, int col) {
    const int l = threadIdx.x & 31, k = unit*16 + (l >> 1), g = col & 7;
#pragma unroll
    for (int i = 0; i < 4; ++i) ((uint32_t *)(b + (k*2 + (col >> 3))*32 + 4*g + i))[l & 1] = gl_bf2(v[2*i], v[2*i + 1]);
}
#ifndef GL_AMD
static __device__ __forceinline__ void gl_mma_bf16(float (&c)[4], uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
#else                       // Radeon: rocm/glimmer
static __device__ __forceinline__ void gl_mma_bf16(float (&c)[4], uint4 a, uint2 b) { gla_tensor_bf16(c, {a.x, a.y, a.z, a.w}, b.x, b.y); }
#endif
// 16 rows x 16 columns per block, 4 warps split K.
static __global__ void gl_mul_bf16(const uint4 *w, const uint2 *b, float *dst, int nrows, int nk) {
    __shared__ float sh[3][8][32];
    const int warp = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, t = l & 3, tile = blockIdx.x;
    const uint4 *wt = w + (int64_t)tile*nk*32 + l;
    float s[2][4] = {};
    constexpr int U = 8;
    uint4 na[U]; uint2 nb[U][2];
    const auto fetch = [&](int k) {
#pragma unroll
        for (int i = 0; i < U; ++i) { na[i] = wt[(k + i)*32]; nb[i][0] = b[(k + i)*64 + l]; nb[i][1] = b[(k + i)*64 + 32 + l]; }
    };
    fetch(warp*U);
    for (int k = warp*U; k < nk; k += 4*U) {
        uint4 ca[U]; uint2 cb[U][2];
#pragma unroll
        for (int i = 0; i < U; ++i) { ca[i] = na[i]; cb[i][0] = nb[i][0]; cb[i][1] = nb[i][1]; }
        if (k + 4*U < nk) fetch(k + 4*U);
#pragma unroll
        for (int i = 0; i < U; ++i) { gl_mma_bf16(s[0], ca[i], cb[i][0]); gl_mma_bf16(s[1], ca[i], cb[i][1]); }
    }
    float *f = &s[0][0];
    if (warp) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sh[warp - 1][i][l] = f[i];
    }
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] += sh[0][i][l] + sh[1][i][l] + sh[2][i][l];
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[(int64_t)(c*8 + 2*t + (i & 1))*nrows + tile*16 + g + 8*(i >> 1)] = s[c][i];
}

// ---- convolution: out[r][c] = (base[0][c] + dyn[r][0][c/16])*h[r][c] + (base[1][c] + dyn[r][1][c/16])*h[r-1][c] ----
// base and dyn point to the side in use.
static __device__ __forceinline__ void gl_conv(float (&v)[8], const float *h, const float *dyn, const float *base, int row, int at) {
    const float d0 = dyn[(int64_t)row*GL_DYN + at/16], d1 = dyn[(int64_t)row*GL_DYN + 416 + at/16];
    float x[8], b[8];
    gl_ld8(x, h + (int64_t)row*GL_EMBD + at); gl_ld8(b, base + at);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = (b[i] + d0)*x[i];
    if (row > 0) {
        gl_ld8(x, h + (int64_t)(row - 1)*GL_EMBD + at); gl_ld8(b, base + GL_EMBD + at);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] += (b[i] + d1)*x[i];
    }
}
static __global__ void gl_conv_quant(const float *n, const float *dyn, const float *base, gl_yout y) {      // side 0
    float v[8];
    const int u = blockIdx.x*2 + (threadIdx.x >> 5), row = blockIdx.y;
    gl_conv(v, n, dyn, base, row, u*256 + (threadIdx.x & 31)*8);
    gl_quant_few(v, y.few, u, row);
}
// x += conv(h) (side 1, skipped without h), then the next norm: float rows, BF16 fragments and, if asked, activations.
static __global__ void gl_conv_resid(float *x, const float *h, const float *dyn, const float *base, const float *w, float *n, uint2 *b, gl_yout y, float *sub) {
    __shared__ float sh[GL_EMBD/256];
    const int l = threadIdx.x & 31, u = threadIdx.x >> 5, row = blockIdx.x, at = threadIdx.x*8;
    float *xp = x + (int64_t)row*GL_EMBD + at;
    float v[8] = {}, xv[8], wv[8], s = 0.0f;
    if (h) gl_conv(v, h, dyn, base, row, at);
    gl_ld8(xv, xp); gl_ld8(wv, w + at);
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] += xv[i]; s += v[i]*v[i]; }
    if (h) gl_st8(xp, v);
    s = gl_lane_sum<32>(s);
    if (l == 0) sh[u] = s;
    __syncthreads();
    s = 0.0f;
#pragma unroll
    for (int i = 0; i < GL_EMBD/256; ++i) s += sh[i];
    s = 1.0f/sqrtf(s/(float)GL_EMBD + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = v[i]*s*wv[i];
    gl_st8(n + (int64_t)row*GL_EMBD + at, v);
    gl_store_bf16(v, b, u, row);
    if (y.few) gl_quant_few(v, y.few, u, row, sub);
}

// ---- positions, keys and values ----
static __device__ __forceinline__ void gl_rope_halves(float (&v)[8], int pos) {     // pairs (i, i+64), base 500000
    const int d = (threadIdx.x & 7)*8;
    const bool up = threadIdx.x & 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v[i], 8);
        const float th = (float)pos*powf(500000.0f, -2.0f*(float)(d + i)/128.0f), c = cosf(th), s = sinf(th);
        v[i] = up ? o*s + v[i]*c : v[i]*c - o*s;
    }
}
struct gl_dqkv_args { const float *q, *k, *v, *qw, *kw; uint32_t *qo; gl_kv kv; const gl_params *p; };
// Block queries, keys and values.  Units of 256 values: 16 of q, 4 of k, 4 of v; 8 warps per block.
static __global__ void gl_dqkv(const gl_dqkv_args a) {
    const int l = threadIdx.x & 31, unit = blockIdx.x*8 + (threadIdx.x >> 5), row = blockIdx.y, pos = a.p->pos0 + row;
    const float *src = unit < 16 ? a.q + (int64_t)row*GL_QDIM + unit*256 : (unit < 20 ? a.k + (unit - 16)*256 : a.v + (unit - 20)*256) + (int64_t)row*1024;
    float v[8];
    gl_ld8(v, src + 8*l);
    if (unit < 20) { gl_head_norm(v, unit < 16 ? a.qw : a.kw, 1e-5f); gl_rope_halves(v, pos); }
    if (unit < 16) {
        ((uint4 *)a.qo)[((int64_t)row*GL_QDIM + unit*256)/8 + l] =
            make_uint4(gl_h2(v[0], v[1]), gl_h2(v[2], v[3]), gl_h2(v[4], v[5]), gl_h2(v[6], v[7]));
        return;
    }
    char *base = unit < 20 ? a.kv.pk : a.kv.pv;
    gl_store_cell(base + (row*GL_DNKV + ((unit - 16) & 3)*2 + (l >> 4))*GL_F16V, v, false);
}
struct gl_inj_args { const float *k[5], *v[5], *kw[5]; char *kc[5], *vc[5]; const gl_params *p; int mask; bool decode; };
// Keys and values of target features -> draft cells.  Block: a row and a layer, 8 warps: 4 units of k, 4 of v.
static __global__ void gl_inject(const gl_inj_args a) {
    const int l = threadIdx.x & 31, w = threadIdx.x >> 5, unit = w & 3, il = blockIdx.x, row = blockIdx.y;
    if (a.decode && row >= a.p->n_acc) return;
    const int pos = (a.decode ? a.p->pos_acc : a.p->pos0) + row;
    const float *src = (w < 4 ? a.k[il] : a.v[il]) + (int64_t)row*1024 + unit*256 + 8*l;
    float v[8];
    gl_ld8(v, src);
    if (w < 4) { gl_head_norm(v, a.kw[il], 1e-5f); gl_rope_halves(v, pos); }
    gl_store_cell((w < 4 ? a.kc[il] : a.vc[il]) + ((int64_t)(pos & a.mask)*GL_DNKV + unit*2 + (l >> 4))*GL_F16V, v, false);
}

// ---- target features: 5 rows of 6656 -> one activation row of 130 units ----
struct gl_caps { const float *c[5]; };
template <bool WIDE>
static __global__ void gl_quant_caps(const gl_caps a, const gl_params *p, gl_yout y) {
    const int l = threadIdx.x & 31, unit = blockIdx.x*5 + (threadIdx.x >> 5), row = blockIdx.y;
    int src = row;
    if (!WIDE) { if (row >= p->n_acc) src = p->acc[0]; else src = p->acc[row]; }
    const float *x = a.c[unit/26] + (int64_t)src*GL_EMBD + (unit%26)*256 + 8*l;
    float v[8];
    gl_ld8(v, x);
    gl_quant<WIDE>(v, y, unit, row);
}

// ---- selector ----
struct gl_lattice { int id[16]; float s[16][16]; };             // s[p][q]: predecessor p, candidate q
static __global__ void gl_select(const gl_top16 *c, const float *gate, const uint16_t *pred, const uint16_t *succ, const gl_params *p, gl_lattice *out) {
    const int pos = blockIdx.x + 1, pi = threadIdx.x >> 4, q = threadIdx.x & 15;
    const int pt = pos == 1 ? p->tok[0] : c[pos - 1].id[pi], qt = c[pos].id[q];
    const uint2 *a = (const uint2 *)(pred + (int64_t)pt*GL_RANK), *b = (const uint2 *)(succ + (int64_t)qt*GL_RANK);
    const float4 *g = (const float4 *)(gate + (int64_t)pos*GL_RANK);
    const auto hi = [](uint32_t v) { return __int_as_float((int)(v & 0xFFFF0000u)); };
    const auto lo = [](uint32_t v) { return __int_as_float((int)(v << 16)); };
    float s = 0.0f;
    for (int i = 0; i < GL_RANK/4; ++i) {
        const uint2 x = a[i], y = b[i]; const float4 z = g[i];
        s += lo(x.x)*z.x*lo(y.x) + hi(x.x)*z.y*hi(y.x) + lo(x.y)*z.z*lo(y.y) + hi(x.y)*z.w*hi(y.y);
    }
    out[pos].s[pi][q] = c[pos].v[q] + s;
    if (pi == 0) out[pos].id[q] = qt;
}
