// Image encoder of Muse Glimmer 1.5: 50 transformer layers over 14x14 patches, then three matrices to the text width.
// Weights stay quantised on the card and are expanded to FP16 one layer at a time.  All products are FP16 MMA with FP32 sums.
//
// Patches are ordered window by window (32x32 patches).  Every window but the last one holds a multiple of 32 patches,
// so windows start on key tile limits and only the last tile of an image can be partial.
#pragma once
#include "attention.cuh"

#define GL_VE    1536           // width
#define GL_VF    8960           // feed-forward
#define GL_VH    16             // heads of GL_VD values
#define GL_VD    96
#define GL_VNL   50
#define GL_VPX   588            // values of a patch: 14x14 of red, green, blue
#define GL_VMAX  4096           // patches of an image, 4 per token
#define GL_VTOK  1024
#define GL_VSIDE 32             // side of a window and of the learned position grid
#define GL_VM    4096           // inner width of the projection
#define GL_VPOS  2049           // positions 1 .. 2048

// Matrix fragments: uint4 [row tile of 16][k tile of 16][lane 4g+t] {row g, row g+8 : k 2t, 2t+1; the same two : k 8+2t, 9+2t}.
// Activations:      uint2 [token group of 8][k tile][lane 4g+t] {token g : k 2t, 2t+1; k 8+2t, 9+2t}.

struct gl_vlerp { int i[4]; float w[4]; };      // four cells of the position grid and their weights
struct gl_vwork { int q0, nq, k0, k1; };        // queries of a block (at most 128), keys they see

// Rows of a GGUF matrix (Q4_1, Q8_0 or BF16) -> fragments.  Block: a row tile.
template <int TYPE>
static __global__ void gl_v_unpack(const uint8_t *w, uint4 *o, int nin) {
    const int l = threadIdx.x & 31, g = l >> 2, t = l & 3, tile = blockIdx.x, nk = nin/16;
    const int64_t stride = TYPE == GLF_Q4_1 ? nin/32*20 : TYPE == GLF_Q8_0 ? nin/32*34 : 2*nin;
    for (int k = threadIdx.x >> 5; k < nk; k += blockDim.x >> 5) {
        uint32_t r[4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint8_t *p = w + (int64_t)(tile*16 + g + 8*i)*stride;
            if constexpr (TYPE == GLF_Q4_1) {
                p += (k >> 1)*20;
                const float2 dm = gl_f2(*(const uint32_t *)p);
                const uint32_t a = *(const uint16_t *)(p + 4 + 2*t) >> (4*(k & 1)), b = *(const uint16_t *)(p + 12 + 2*t) >> (4*(k & 1));
                r[i]     = gl_h2(dm.x*(float)(a & 15) + dm.y, dm.x*(float)((a >> 8) & 15) + dm.y);
                r[2 + i] = gl_h2(dm.x*(float)(b & 15) + dm.y, dm.x*(float)((b >> 8) & 15) + dm.y);
            } else if constexpr (TYPE == GLF_Q8_0) {
                p += (k >> 1)*34;
                const float d = __half2float(*(const half *)p);
                const int8_t *q = (const int8_t *)p + 2 + 16*(k & 1) + 2*t;
                r[i]     = gl_h2(d*(float)q[0], d*(float)q[1]);
                r[2 + i] = gl_h2(d*(float)q[8], d*(float)q[9]);
            } else {
                const uint32_t a = ((const uint32_t *)p)[8*k + t], b = ((const uint32_t *)p)[8*k + 4 + t];
                r[i]     = gl_h2(__int_as_float((int)(a << 16)), __int_as_float((int)(a & 0xFFFF0000u)));
                r[2 + i] = gl_h2(__int_as_float((int)(b << 16)), __int_as_float((int)(b & 0xFFFF0000u)));
            }
        }
        o[((int64_t)tile*nk + k)*32 + l] = make_uint4(r[0], r[1], r[2], r[3]);
    }
}

#ifndef GL_AMD
static __device__ __forceinline__ void gl_cp16(void *dst, const void *src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src));
}
#else                       // Radeon: rocm/glimmer
static __device__ __forceinline__ void gl_cp16(void *dst, const void *src) { gla_copy16((uint32_t)__cvta_generic_to_shared(dst), src); }
#endif
static __device__ __forceinline__ float gl_gelu(float x) { return 0.5f*x*(1.0f + erff(x*0.70710678118654752f)); }

// out = x * w^T + bias as floats, or GELU(out) as the activations of the next matrix.
// Block: 128 outputs x 128 tokens, a warp has 32 x 64 of them.
template <bool GELU>
static __global__ void __launch_bounds__(256, 2) gl_v_mul(const uint4 *w, const uint2 *x, const float *bias, void *out, int nk, int nout) {
    constexpr int S = 4;
    __shared__ __align__(16) uint4 sw[S][256], sx[S][256];
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, wo = (tid >> 5) & 3, wt = tid >> 7;
    const uint4 *pw = w + ((int64_t)(blockIdx.x*8 + (tid >> 5))*nk)*32 + lane;
    const uint4 *px = (const uint4 *)x + ((int64_t)(blockIdx.y*16 + (tid >> 4))*nk)*16 + (tid & 15);
    const auto fetch = [&](int k) {
        if (k < nk) { gl_cp16(&sw[k & (S - 1)][tid], pw + (int64_t)k*32); gl_cp16(&sx[k & (S - 1)][tid], px + (int64_t)k*16); }
#ifndef GL_AMD
        asm volatile("cp.async.commit_group;");
#endif
    };
    float c[2][8][4] = {};
#pragma unroll
    for (int k = 0; k < S - 1; ++k) fetch(k);
#pragma unroll 1
    for (int k = 0; k < nk; ++k) {
#ifndef GL_AMD
        asm volatile("cp.async.wait_group %0;" :: "n"(S - 2));
#endif
        __syncthreads();
        fetch(k + S - 1);                       // into the slot of step k - 1, which every warp has left
        const int s = k & (S - 1);
        const uint4 a0 = sw[s][wo*64 + lane], a1 = sw[s][wo*64 + 32 + lane];
        const uint32_t f0[4] = {a0.x, a0.y, a0.z, a0.w}, f1[4] = {a1.x, a1.y, a1.z, a1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint2 b = ((const uint2 *)sx[s])[(wt*8 + j)*32 + lane];
            gl_mma_f16(c[0][j], f0, b.x, b.y);
            gl_mma_f16(c[1][j], f1, b.x, b.y);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = blockIdx.x*128 + wo*32 + i*8 + g;
        const float bi = bias ? bias[row] : 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int grp = blockIdx.y*16 + wt*8 + j;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float v = c[i >> 1][j][2*(i & 1) + e] + bi;
                if constexpr (GELU) {
                    half *o = (half *)out + ((int64_t)grp*(nout/16) + (row >> 4))*128;
                    o[(4*(2*t + e) + ((row & 7) >> 1))*4 + 2*((row >> 3) & 1) + (row & 1)] = __float2half_rn(gl_gelu(v));
                } else ((float *)out)[((int64_t)grp*8 + 2*t + e)*nout + row] = v;
            }
        }
    }
}

// Patches -> width, in FP32: flat areas are small differences of large sums, and every later layer sees their error.
// Block: 8 patches, a thread has 8 outputs.  w: [value][output].
static __global__ void gl_v_patch(const uint8_t *px, const float *w, float *out) {
    __shared__ float p[GL_VPX][8];
    const int tid = threadIdx.x, p0 = blockIdx.x*8;
    for (int i = tid; i < GL_VPX*8; i += blockDim.x) p[i >> 3][i & 7] = ((float)px[(p0 + (i & 7))*GL_VPX + (i >> 3)]/255.0f - 0.5f)/0.5f;
#ifdef GLV_PX16      // checks only: llama.cpp rounds the pixels to FP16
    for (int i = tid; i < GL_VPX*8; i += blockDim.x) p[i >> 3][i & 7] = __half2float(__float2half_rn(p[i >> 3][i & 7]));
#endif
    __syncthreads();
    float c[8][8] = {}, v[8];
#pragma unroll 4
    for (int k = 0; k < GL_VPX; ++k) {
        gl_ld8(v, w + k*GL_VE + tid*8);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float x = p[k][j];
#pragma unroll
            for (int i = 0; i < 8; ++i) c[j][i] += x*v[i];
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) gl_st8(out + (int64_t)(p0 + j)*GL_VE + tid*8, c[j]);
}

struct gl_vnorm_args {
    const float *x, *h;                 // x + h is normalised (h may be null)
    const float *w, *b;
    const float *grid; const gl_vlerp *lerp;    // learned positions to add first, or null
    float *xo;                          // x + h, or null
    float *fo; uint2 *act;              // result as floats, or as activations
};
// Layer norm of a patch per block, 192 threads of 8 values.
static __global__ void gl_v_norm(const gl_vnorm_args a) {
    __shared__ float sh[2][GL_VE/256];
    const int tid = threadIdx.x, l = tid & 31, u = tid >> 5, row = blockIdx.x, at = tid*8;
    float v[8], z[8];
    gl_ld8(v, a.x + (int64_t)row*GL_VE + at);
    if (a.h) {
        gl_ld8(z, a.h + (int64_t)row*GL_VE + at);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] += z[i];
    }
    if (a.grid) {
        const gl_vlerp p = a.lerp[row];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            gl_ld8(z, a.grid + (int64_t)p.i[j]*GL_VE + at);
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] += p.w[j]*z[i];
        }
    }
    if (a.xo) gl_st8(a.xo + (int64_t)row*GL_VE + at, v);
    const auto total = [&](int j, float s) {
        s = gl_lane_sum<32>(s);
        if (l == 0) sh[j][u] = s;
        __syncthreads();
        s = 0.0f;
#pragma unroll
        for (int i = 0; i < GL_VE/256; ++i) s += sh[j][i];
        return s;
    };
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += v[i];
    const float mean = total(0, s)/(float)GL_VE;
    s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] -= mean; s += v[i]*v[i]; }
    const float n = 1.0f/sqrtf(total(1, s)/(float)GL_VE + 1e-5f);
    float w[8];
    gl_ld8(w, a.w + at); gl_ld8(z, a.b + at);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = v[i]*n*w[i] + z[i];
    if (a.fo) { gl_st8(a.fo + (int64_t)row*GL_VE + at, v); return; }
    uint2 *o = a.act + ((int64_t)(row >> 3)*(GL_VE/16) + (tid >> 1))*32 + 4*(row & 7);
#pragma unroll
    for (int i = 0; i < 4; ++i) ((uint32_t *)(o + i))[tid & 1] = gl_h2(v[2*i], v[2*i + 1]);
}

// Queries, keys or values to FP16, [patch][head][96].  tab: rotations [position][24], half the head turns with the column
// of the patch, half with its row; null for the values.
static __global__ void gl_v_heads(const float *h, uint32_t *o, const float2 *tab, const ushort2 *pos) {
    const int tid = threadIdx.x, row = blockIdx.x, d = (tid*8) % GL_VD;
    float v[8];
    gl_ld8(v, h + (int64_t)row*GL_VE + tid*8);
    if (tab) {
        const int p = d/2 < GL_VD/4 ? pos[row].x : pos[row].y, f = (d/2) % (GL_VD/4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 cs = tab[p*(GL_VD/4) + f + i];
            const float a = v[2*i], b = v[2*i + 1];
            v[2*i] = a*cs.x - b*cs.y; v[2*i + 1] = a*cs.y + b*cs.x;
        }
    }
    ((uint4 *)o)[(int64_t)row*(GL_VE/8) + tid] = make_uint4(gl_h2(v[0], v[1]), gl_h2(v[2], v[3]), gl_h2(v[4], v[5]), gl_h2(v[6], v[7]));
}

#ifndef GL_AMD
// Attention of one head for up to 128 patches, 16 per warp.  Same scheme as gl_attn: tiles of 32 keys, running softmax.
static __global__ void __launch_bounds__(256, 1) gl_v_attn(const uint32_t *q, const uint32_t *kk, const uint32_t *vv, uint2 *out, const gl_vwork *work) {
    __shared__ __align__(128) half sk[GL_KT][128], sv[GL_KT][128];      // pieces of 8 values, piece c at c ^ (key & 7)
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, h = blockIdx.x;
    const gl_vwork w = work[blockIdx.y];
    const int r0 = w.q0 + (tid >> 5)*16 + g, end = w.q0 + w.nq, row[2] = {r0, r0 + 8};
    const bool busy = (tid >> 5)*16 < w.nq;
    uint32_t qf[6][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t *p = q + ((int64_t)min(row[i], end - 1)*GL_VE + h*GL_VD)/2;
#pragma unroll
        for (int d = 0; d < 6; ++d) { qf[d][i] = p[d*8 + t]; qf[d][2 + i] = p[d*8 + 4 + t]; }
    }
    const int key = (tid & 127) >> 2, blk = tid & 3;
    const uint32_t *src = tid >> 7 ? vv : kk;
    uint4 raw[3];
    const auto fetch = [&](int k0) {
        const uint4 *p = (const uint4 *)src + ((int64_t)min(k0 + key, w.k1 - 1)*GL_VE + h*GL_VD)/8 + 3*blk;
#pragma unroll
        for (int i = 0; i < 3; ++i) raw[i] = p[i];
    };
    fetch(w.k0);
    float o[12][4] = {}, mx[2] = {-1e30f, -1e30f}, ss[2] = {0.0f, 0.0f};
#pragma unroll 1
    for (int k0 = w.k0; k0 < w.k1; k0 += GL_KT) {
        __syncthreads();
        uint4 *dst = (uint4 *)(tid >> 7 ? sv[key] : sk[key]);
#pragma unroll
        for (int i = 0; i < 3; ++i) dst[(3*blk + i) ^ (key & 7)] = raw[i];
        if (k0 + GL_KT < w.k1) fetch(k0 + GL_KT);
        __syncthreads();
        if (!busy) continue;

        float s[4][4] = {};
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int d = 0; d < 6; d += 2) {
                uint32_t b[4];
                gl_ldm4<false>(b, &sk[8*n + (lane & 7)][8*((2*d + (lane >> 3)) ^ (lane & 7))]);
                gl_mma_f16(s[n], qf[d], b[0], b[1]);
                gl_mma_f16(s[n], qf[d + 1], b[2], b[3]);
            }
        float m[2] = {-1e30f, -1e30f};
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                s[n][l] = k0 + 8*n + 2*t + (l & 1) < w.k1 ? s[n][l]*0.10206207261596577f : -1e30f;      // 1/sqrt(96)
                m[l >> 1] = fmaxf(m[l >> 1], s[n][l]);
            }
        float f[2], sum[2] = {0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 2; ++i) { m[i] = fmaxf(gl_lane_max<4>(m[i]), mx[i]); f[i] = expf(mx[i] - m[i]); mx[i] = m[i]; }
        uint32_t pf[2][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int l = 0; l < 4; ++l) { s[n][l] = s[n][l] <= -1e30f ? 0.0f : expf(s[n][l] - m[l >> 1]); sum[l >> 1] += s[n][l]; }
            pf[n >> 1][2*(n & 1)] = gl_h2(s[n][0], s[n][1]);
            pf[n >> 1][2*(n & 1) + 1] = gl_h2(s[n][2], s[n][3]);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) ss[i] = ss[i]*f[i] + gl_lane_sum<4>(sum[i]);
#pragma unroll
        for (int n = 0; n < 12; ++n) { o[n][0] *= f[0]; o[n][1] *= f[0]; o[n][2] *= f[1]; o[n][3] *= f[1]; }
#pragma unroll
        for (int kb = 0; kb < 2; ++kb)
#pragma unroll
            for (int n = 0; n < 12; n += 2) {
                uint32_t b[4];
                gl_ldm4<true>(b, &sv[16*kb + (lane & 15)][8*((n + (lane >> 4)) ^ (lane & 7))]);
                gl_mma_f16(o[n], pf[kb], b[0], b[1]);
                gl_mma_f16(o[n + 1], pf[kb], b[2], b[3]);
            }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (row[i] >= end) continue;            // the next rows can belong to another window
        const float inv = 1.0f/ss[i];
        uint2 *p = out + ((int64_t)(row[i] >> 3)*(GL_VE/16) + h*(GL_VD/16))*32 + 4*(row[i] & 7) + t;
#pragma unroll
        for (int n = 0; n < 12; ++n) ((uint32_t *)(p + (n >> 1)*32))[n & 1] = gl_h2(o[n][2*i]*inv, o[n][2*i + 1]*inv);
    }
}
#else
#include "../../rocm/glimmer/vision.cuh"
#endif

// Four neighbouring patches -> one token of 6144 values: value 4c + s is channel c of patch s.
static __global__ void gl_v_merge(const float *h, const int4 *from, uint2 *act) {
    const int row = blockIdx.x;
    const int4 p = from[row];
    for (int c = threadIdx.x; c < GL_VE; c += blockDim.x) {
        uint2 *o = act + ((int64_t)(row >> 3)*(4*GL_VE/16) + (c >> 2))*32 + 4*(row & 7) + 2*(c & 1);
        const int w = (c >> 1) & 1;
        ((uint32_t *)o)[w]       = gl_h2(h[(int64_t)p.x*GL_VE + c], h[(int64_t)p.y*GL_VE + c]);
        ((uint32_t *)(o + 1))[w] = gl_h2(h[(int64_t)p.z*GL_VE + c], h[(int64_t)p.w*GL_VE + c]);
    }
}

// Image tokens enter the text model like embeddings: RMS norm, eps 1e-5.
static __global__ void gl_v_rows(const float *v, float *x) {
    __shared__ float sh[GL_EMBD/256];
    const int l = threadIdx.x & 31, u = threadIdx.x >> 5;
    const int64_t at = (int64_t)blockIdx.x*GL_EMBD + threadIdx.x*8;
    float a[8], q = 0.0f;
    gl_ld8(a, v + at);
#pragma unroll
    for (int i = 0; i < 8; ++i) q += a[i]*a[i];
    q = gl_lane_sum<32>(q);
    if (l == 0) sh[u] = q;
    __syncthreads();
    q = 0.0f;
#pragma unroll
    for (int i = 0; i < GL_EMBD/256; ++i) q += sh[i];
    const float f = 1.0f/sqrtf(q/(float)GL_EMBD + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] *= f;
    gl_st8(x + at, a);
}
