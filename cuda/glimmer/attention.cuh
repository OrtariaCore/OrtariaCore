// Norms, rotary positions, KV cells and FP16 MMA attention.
#pragma once
#include "layout.cuh"

// KV cell of one KV head: 128 values.  F16: 256 bytes.  Q4_1: 4 x {half d, half min, 32 nibbles in order}.
static constexpr int GL_F16V = 256;

struct gl_kv {
    char *k, *v;            // committed cells, [cell][kv head]
    char *pk, *pv;          // cells of the rows of a decode pass, [row][kv head]
    int   mask;             // cell = position & mask
    int   window;           // 0: global
    int   q4;               // cells are Q4_1, keys and values are Hadamard-rotated
    int   nkv;              // KV heads
};

static __device__ __forceinline__ uint32_t gl_h2(float a, float b) {
    const half2 h = __float22half2_rn(make_float2(a, b));
    return *(const uint32_t *)&h;
}
static __device__ __forceinline__ float2 gl_f2(uint32_t v) { return __half22float2(*(const half2 *)&v); }

// Orthonormal Walsh-Hadamard transform over groups of 8*NL values (NL lanes).
template <int NL> static __device__ __forceinline__ void gl_fwht(float (&v)[8]) {
#pragma unroll
    for (int s = 1; s < 8; s <<= 1)
#pragma unroll
        for (int i = 0; i < 8; ++i) if (!(i & s)) { const float a = v[i], b = v[i + s]; v[i] = a + b; v[i + s] = a - b; }
#pragma unroll
    for (int s = 1; s < NL; s <<= 1)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[i], s);
            v[i] = (threadIdx.x & s) ? o - v[i] : v[i] + o;
        }
    const float n = NL == 8 ? 0.125f : 0.08838834764831845f;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= n;
}

static __device__ __forceinline__ void gl_store_cell(char *cell, float (&v)[8], bool q4) {   // cell of this lane's head
    const int d = threadIdx.x & 15;
    if (!q4) {
        ((uint4 *)cell)[d] = make_uint4(gl_h2(v[0], v[1]), gl_h2(v[2], v[3]), gl_h2(v[4], v[5]), gl_h2(v[6], v[7]));
        return;
    }
    float lo = v[0], hi = v[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) { lo = fminf(lo, v[i]); hi = fmaxf(hi, v[i]); }
    hi = gl_lane_max<4>(hi); lo = -gl_lane_max<4>(-lo);
    const float dl = (hi - lo)/15.0f, id = dl != 0.0f ? 1.0f/dl : 0.0f;
    uint32_t w = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) w |= (uint32_t)min(15, (int)((v[i] - lo)*id + 0.5f)) << (4*i);
    uint32_t *b = (uint32_t *)cell + 5*(d >> 2);
    b[1 + (d & 3)] = w;
    if ((d & 3) == 0) b[0] = gl_h2(dl, lo);
}

static __device__ __forceinline__ void gl_head_norm(float (&v)[8], const float *w, float eps) {
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += v[i]*v[i];
    s = 1.0f/sqrtf(gl_lane_sum<16>(s)/128.0f + eps);
    const int d = (threadIdx.x & 15)*8;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = v[i]*s*w[d + i];
}

// Rotation of dims (dim, dim + 1) at a position, base 500000.  In turns, with the rounding error of the product
// put back: exact range reduction, and no slow path as in cosf.
static __device__ __forceinline__ void gl_rope_cs(int pos, int dim, float &c, float &s) {
    const float f = 0.15915494309189535f*exp2f(-(float)dim*0.1479028794478451f), x = (float)pos;      // log2(500000)/128
    const float p = x*f, e = fmaf(x, f, -p), r = (p - rintf(p)) + e;
    sincospif(2.0f*r, &s, &c);
}
// pairs (2i, 2i+1)
static __device__ __forceinline__ void gl_rope_pairs(float (&v)[8], int pos) {
    const int d = (threadIdx.x & 15)*8;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        float c, s;
        gl_rope_cs(pos, d + i, c, s);
        const float a = v[i], b = v[i + 1];
        v[i] = a*c - b*s; v[i + 1] = a*s + b*c;
    }
}

struct gl_qkv_args {
    const float *q, *k, *v;             // [row][4096], [row][256], [row][256]
    const float *qw, *kw;               // head norm weights
    uint32_t    *qo;                    // [row][32][128] f16
    gl_kv        kv;
    const gl_params *p;
    int          nrows;
    bool         decode;
};

// Target queries, keys and values.  A warp handles 2 heads of a row; 6 warps per block, 3 blocks per row.
static __global__ void gl_qkv(const gl_qkv_args a) {
    const int l = threadIdx.x & 31, unit = blockIdx.x*6 + (threadIdx.x >> 5), row = blockIdx.y;
    const float *src = unit < 16 ? a.q + (int64_t)row*GL_QDIM + unit*256 : (unit == 16 ? a.k : a.v) + (int64_t)row*256;
    float v[8];
    gl_ld8(v, src + 8*l);
    const int pos = a.p->pos0 + (a.decode ? a.p->depth[row] : row);
    if (unit < 17) {
        gl_head_norm(v, unit < 16 ? a.qw : a.kw, 1e-5f);
        if (a.kv.window) gl_rope_pairs(v, pos);
        if (a.kv.q4) gl_fwht<16>(v);
    } else if (a.kv.q4) gl_fwht<8>(v);
    if (unit < 16) {
        ((uint4 *)a.qo)[((int64_t)row*GL_QDIM + unit*256)/8 + l] =
            make_uint4(gl_h2(v[0], v[1]), gl_h2(v[2], v[3]), gl_h2(v[4], v[5]), gl_h2(v[6], v[7]));
        return;
    }
    const int bytes = a.kv.q4 ? GL_Q4V : GL_F16V;
    char *base = unit == 16 ? (a.decode ? a.kv.pk : a.kv.k) : (a.decode ? a.kv.pv : a.kv.v);
    const int64_t cell = a.decode ? row : (pos & a.kv.mask);
    gl_store_cell(base + (cell*a.kv.nkv + (l >> 4))*bytes, v, a.kv.q4);
}

#ifndef GL_AMD
static __device__ __forceinline__ void gl_mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <bool TRANS> static __device__ __forceinline__ void gl_ldm4(uint32_t (&r)[4], const void *p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    if (TRANS) asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    else       asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
#else                       // Radeon: rocm/glimmer
static __device__ __forceinline__ void gl_mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) { gla_tensor_f16(c, a, b0, b1); }
#endif

struct gl_attn_args {
    const uint32_t  *q;                 // [row][heads][128] f16
    gl_kv            kv;
    const gl_params *p;
    uint32_t        *out;               // [split][row][heads][128] f16, normalised within the split
    float2          *ms;                // [split][row][heads] {max score, sum of exp(score - max)}
    int              nrows, nsplit;
    bool             decode;
};

#define GL_KT 32                        // keys of a tile

#ifndef GL_AMD
// A warp computes 16 (row, query head) pairs of a KV head: 1 row x 16 heads (target) or 4 rows x 4 heads (draft).
// A block has a KV head, a range of key tiles, and 8 rows (target) or 16 (draft, 4 of the 8 warps only load keys).
template <bool Q4, int NQ>
static __global__ void __launch_bounds__(256, 1) gl_attn(const gl_attn_args a) {
    // Swizzled: rows read together by ldmatrix must fall in different banks (4 cycles instead of 32).
    __shared__ __align__(128) half sk[GL_KT][128], sv[GL_KT][128];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    constexpr int RW = 16/NQ, BR = RW == 1 ? 8 : 16;
    const int row0 = blockIdx.x*BR, h = blockIdx.y, split = blockIdx.z, last = min(row0 + BR - 1, a.nrows - 1);
    const bool work = warp*RW < BR;
    const int row[2]  = {min(row0 + warp*RW + g/NQ, a.nrows - 1), min(row0 + warp*RW + (g + 8)/NQ, a.nrows - 1)};
    const int head[2] = {h*NQ + g%NQ, h*NQ + (g + 8)%NQ};
    const int pos0 = a.p->pos0, win = a.kv.window;
    int lo[2], hi[2], first, end;       // visible positions of the two rows of the lane, key range of the block
    uint32_t anc[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int qpos = pos0 + (a.decode ? a.p->depth[row[i]] : row[i]);
        lo[i] = win ? max(0, qpos - win + 1) : 0;
        hi[i] = a.decode ? pos0 - 1 : qpos;
        if (a.decode) anc[i] = a.p->anc[row[i]];
    }
    first = win ? max(0, pos0 + (a.decode ? 0 : row0) - win + 1) : 0;
    end   = a.decode ? pos0 : pos0 + last + 1;
    const int kt0 = first/GL_KT, nkt = (end + GL_KT - 1)/GL_KT - kt0, ntot = nkt + (a.decode ? 1 : 0);
    const int it0 = (int)((int64_t)ntot*split/a.nsplit), it1 = (int)((int64_t)ntot*(split + 1)/a.nsplit);

    uint32_t qf[8][4];
    const uint32_t *q0 = a.q + ((int64_t)row[0]*GL_QDIM + head[0]*128)/2, *q1 = a.q + ((int64_t)row[1]*GL_QDIM + head[1]*128)/2;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        const uint2 x0 = make_uint2(q0[d*8 + t], q0[d*8 + 4 + t]);
        const uint2 x1 = make_uint2(q1[d*8 + t], q1[d*8 + 4 + t]);
        qf[d][0] = x0.x; qf[d][1] = x1.x; qf[d][2] = x0.y; qf[d][3] = x1.y;
    }

    // thread -> 32 values of one key or value vector
    const int isv = tid >> 7, key = (tid & 127) >> 2, blk = tid & 3;
    constexpr int bytes = Q4 ? GL_Q4V : GL_F16V;
    uint32_t raw[Q4 ? 5 : 16];
    const auto fetch = [&](int it) {
        const bool prov = it >= nkt;
        const char *base = prov ? (isv ? a.kv.pv : a.kv.pk) : (isv ? a.kv.v : a.kv.k);
        const int64_t cell = prov ? min(key, GL_ROWS - 1) : (((kt0 + it)*GL_KT + key) & a.kv.mask);
        const char *s = base + (cell*a.kv.nkv + h)*bytes;
        if constexpr (Q4) {
            const uint32_t *b = (const uint32_t *)s + 5*blk;
#pragma unroll
            for (int i = 0; i < 5; ++i) raw[i] = b[i];
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 x = ((const uint4 *)s)[4*blk + i];
                raw[4*i] = x.x; raw[4*i + 1] = x.y; raw[4*i + 2] = x.z; raw[4*i + 3] = x.w;
            }
        }
    };
    if (it0 < it1) fetch(it0);

    float o[16][4] = {}, mx[2] = {-1e30f, -1e30f}, ss[2] = {0.0f, 0.0f};
    for (int it = it0; it < it1; ++it) {
        __syncthreads();
        uint4 *dst = (uint4 *)(isv ? sv[key] : sk[key]);        // piece c of 8 values sits at c ^ (key & 7)
        const int sw = key & 7;
        if constexpr (Q4) {
            const float2 dm = gl_f2(raw[0]);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t h[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t w = raw[1 + c] >> (8*i);
                    h[i] = gl_h2(dm.x*(float)(w & 15) + dm.y, dm.x*(float)((w >> 4) & 15) + dm.y);
                }
                dst[(4*blk + c) ^ sw] = make_uint4(h[0], h[1], h[2], h[3]);
            }
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) dst[(4*blk + c) ^ sw] = make_uint4(raw[4*c], raw[4*c + 1], raw[4*c + 2], raw[4*c + 3]);
        }
        if (it + 1 < it1) fetch(it + 1);
        __syncthreads();
        if (!work) continue;

        float s[4][4] = {};
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int d = 0; d < 8; d += 2) {
                uint32_t b[4];
                gl_ldm4<false>(b, &sk[8*n + (lane & 7)][8*((2*d + (lane >> 3)) ^ (lane & 7))]);
                gl_mma_f16(s[n], qf[d], b[0], b[1]);
                gl_mma_f16(s[n], qf[d + 1], b[2], b[3]);
            }
        const bool prov = it >= nkt;
        const int p0 = prov ? 0 : (kt0 + it)*GL_KT;
        float m0 = -1e30f, m1 = -1e30f;
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int kp = p0 + 8*n + 2*t + l;
                const bool ok0 = prov ? (kp < GL_ROWS && ((anc[0] >> kp) & 1)) : (kp >= lo[0] && kp <= hi[0]);
                const bool ok1 = prov ? (kp < GL_ROWS && ((anc[1] >> kp) & 1)) : (kp >= lo[1] && kp <= hi[1]);
                s[n][l]     = ok0 ? s[n][l]*0.08838834764831845f : -1e30f;
                s[n][l + 2] = ok1 ? s[n][l + 2]*0.08838834764831845f : -1e30f;
                m0 = fmaxf(m0, s[n][l]); m1 = fmaxf(m1, s[n][l + 2]);
            }
        m0 = fmaxf(gl_lane_max<4>(m0), mx[0]); m1 = fmaxf(gl_lane_max<4>(m1), mx[1]);
        const float f0 = expf(mx[0] - m0), f1 = expf(mx[1] - m1);
        mx[0] = m0; mx[1] = m1;
        float a0 = 0.0f, a1 = 0.0f;
        uint32_t pf[2][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                s[n][l] = s[n][l] <= -1e30f ? 0.0f : expf(s[n][l] - m0);
                s[n][l + 2] = s[n][l + 2] <= -1e30f ? 0.0f : expf(s[n][l + 2] - m1);
                a0 += s[n][l]; a1 += s[n][l + 2];
            }
            pf[n >> 1][2*(n & 1)] = gl_h2(s[n][0], s[n][1]);
            pf[n >> 1][2*(n & 1) + 1] = gl_h2(s[n][2], s[n][3]);
        }
        ss[0] = ss[0]*f0 + gl_lane_sum<4>(a0); ss[1] = ss[1]*f1 + gl_lane_sum<4>(a1);
#pragma unroll
        for (int n = 0; n < 16; ++n) { o[n][0] *= f0; o[n][1] *= f0; o[n][2] *= f1; o[n][3] *= f1; }
#pragma unroll
        for (int kb = 0; kb < 2; ++kb)
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];
                // matrices 0, 1: keys 0-7 and 8-15 of dims 8n..; 2, 3: the next 8 dims
                gl_ldm4<true>(b, &sv[16*kb + (lane & 15)][8*((n + (lane >> 4)) ^ (lane & 7))]);
                gl_mma_f16(o[n], pf[kb], b[0], b[1]);
                gl_mma_f16(o[n + 1], pf[kb], b[2], b[3]);
            }
    }
    if (!work || row0 + warp*RW >= a.nrows) return;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float inv = ss[i] > 0.0f ? 1.0f/ss[i] : 0.0f;
        const int64_t r = (int64_t)split*a.nrows + row[i];
        uint32_t *out = a.out + (r*GL_QDIM + head[i]*128)/2;
#pragma unroll
        for (int n = 0; n < 16; ++n) out[4*n + t] = gl_h2(o[n][2*i]*inv, o[n][2*i + 1]*inv);
        if (t == 0) a.ms[r*GL_NHEAD + head[i]] = make_float2(mx[i], ss[i]);
    }
}
#else
#include "../../rocm/glimmer/attention.cuh"
#endif

struct gl_comb_args {
    const uint32_t *part; const float2 *ms;
    const float *gate;                  // [row][4096] or null
    gl_yout y;
    int nrows, nsplit;
    bool unrotate;
};

// Joins the key splits, undoes the rotation, applies the gate and quantises.  A warp: 2 heads of a row.
// sub: sums of the sub-blocks (gl_quant), for a matrix with 8 scales per block.
template <bool WIDE, bool SUB = false>
static __global__ void gl_combine(const gl_comb_args a, void *sub) {
    const int l = threadIdx.x & 31, unit = blockIdx.x*4 + (threadIdx.x >> 5), row = blockIdx.y, head = unit*2 + (l >> 4);
    float v[8] = {}, mx = -1e30f, sum = 0.0f;
    constexpr int CH = 13;              // splits whose loads are issued together
#pragma unroll 1
    for (int s0 = 0; s0 < a.nsplit; s0 += CH) {
        float2 m[CH]; uint4 x[CH];
#pragma unroll
        for (int i = 0; i < CH; ++i) {
            m[i] = make_float2(-1e30f, 0.0f);
            if (s0 + i < a.nsplit) {
                const int64_t r = (int64_t)(s0 + i)*a.nrows + row;
                m[i] = a.ms[r*GL_NHEAD + head]; x[i] = ((const uint4 *)a.part)[(r*GL_QDIM + unit*256)/8 + l];
            }
        }
        float mn = mx;
#pragma unroll
        for (int i = 0; i < CH; ++i) mn = fmaxf(mn, m[i].x);
        const float f = expf(mx - mn);
        mx = mn; sum *= f;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= f;
#pragma unroll
        for (int i = 0; i < CH; ++i) if (m[i].y > 0.0f) {
            const float w = expf(m[i].x - mx)*m[i].y;
            const float2 p0 = gl_f2(x[i].x), p1 = gl_f2(x[i].y), p2 = gl_f2(x[i].z), p3 = gl_f2(x[i].w);
            v[0] += w*p0.x; v[1] += w*p0.y; v[2] += w*p1.x; v[3] += w*p1.y;
            v[4] += w*p2.x; v[5] += w*p2.y; v[6] += w*p3.x; v[7] += w*p3.y;
            sum += w;
        }
    }
    const float inv = 1.0f/sum;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv;
    if (a.unrotate) gl_fwht<8>(v);
    if (a.gate) {
        float gt[8];
        gl_ld8(gt, a.gate + (int64_t)row*GL_QDIM + unit*256 + 8*l);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= 1.0f/(1.0f + expf(-gt[i]));
    }
    gl_quant<WIDE, SUB>(v, a.y, unit, row, sub);
}

struct gl_resid_args {
    const float *x, *h;                 // residual, sublayer output (null: none)
    const float *wpost;                 // weights of the norm of h (null: h is added as is)
    const float *wnext;                 // weights of the next norm
    float *xo;                          // new residual (may be x)
    gl_yout y;
    float eps_post, eps_next;
    void *sub;                          // SUB: sums of the sub-blocks (gl_quant)
};

// xo = x + norm(h)*wpost, then norm(xo)*wnext is quantised.  A block is a row, a warp a unit of 256 values.
// PARTS: h is the sum of that many products, GL_ROWS rows apart (gl_ffn3).
template <bool WIDE, bool SUB = false, int PARTS = 1>
static __global__ void gl_resid(const gl_resid_args a) {
    // One reduction for both norms: |xo|^2 = |x|^2 + 2c<x, wh> + c^2|wh|^2 with c = 1/rms(h).
    __shared__ float4 sh[GL_EMBD/256];
    const int l = threadIdx.x & 31, u = threadIdx.x >> 5, row = blockIdx.x, at = threadIdx.x*8;
    float v[8], hv[8] = {}, w[8], wn[8];
    float4 s = {0.0f, 0.0f, 0.0f, 0.0f};
    gl_ld8(v, a.x + (int64_t)row*GL_EMBD + at);
    if (a.h) gl_ld8(hv, a.h + (int64_t)row*GL_EMBD + at);
#pragma unroll
    for (int p = 1; p < PARTS; ++p) {
        float o[8];
        gl_ld8(o, a.h + (int64_t)(p*GL_ROWS + row)*GL_EMBD + at);
#pragma unroll
        for (int i = 0; i < 8; ++i) hv[i] += o[i];
    }
    if (a.wpost) gl_ld8(w, a.wpost + at);
    gl_ld8(wn, a.wnext + at);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (a.wpost) { s.x += hv[i]*hv[i]; hv[i] *= w[i]; }
        s.y += v[i]*v[i]; s.z += v[i]*hv[i]; s.w += hv[i]*hv[i];
    }
    s.x = gl_lane_sum<32>(s.x); s.y = gl_lane_sum<32>(s.y); s.z = gl_lane_sum<32>(s.z); s.w = gl_lane_sum<32>(s.w);
    if (l == 0) sh[u] = s;
    __syncthreads();
    s = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < GL_EMBD/256; ++i) { const float4 p = sh[i]; s.x += p.x; s.y += p.y; s.z += p.z; s.w += p.w; }
    const float c = a.wpost ? 1.0f/sqrtf(s.x/(float)GL_EMBD + a.eps_post) : 1.0f;
    const float n = 1.0f/sqrtf(fmaxf(s.y + 2.0f*c*s.z + c*c*s.w, 0.0f)/(float)GL_EMBD + a.eps_next);
    if (a.h) {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] += c*hv[i];
        gl_st8(a.xo + (int64_t)row*GL_EMBD + at, v);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = v[i]*n*wn[i];
    if (a.y.few || a.y.wide.q) gl_quant<WIDE, SUB>(v, a.y, u, row, a.sub);
}

// Rows of floats -> activations.  A warp quantises one unit; 4 warps per block.
template <bool WIDE, bool SUB = false>
static __global__ void gl_quant_rows(const float *x, gl_yout y, int nunits, void *sub) {
    const int l = threadIdx.x & 31, unit = blockIdx.x*4 + (threadIdx.x >> 5), row = blockIdx.y;
    if (unit >= nunits) return;
    float v[8];
    gl_ld8(v, x + ((int64_t)row*nunits + unit)*256 + 8*l);
    gl_quant<WIDE, SUB>(v, y, unit, row, sub);
}

// Embedding rows.  norm: plain RMS norm with eps 1e-5 (the target; the draft takes the raw rows).
static __device__ __forceinline__ void gl_embed_out(float (&v)[8], float *x, int row, bool norm) {
    __shared__ float sh[GL_EMBD/256];
    float f = 1.0f;
    if (norm) {
        float q = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) q += v[i]*v[i];
        q = gl_lane_sum<32>(q);
        if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = q;
        __syncthreads();
        q = 0.0f;
#pragma unroll
        for (int i = 0; i < GL_EMBD/256; ++i) q += sh[i];
        f = 1.0f/sqrtf(q/(float)GL_EMBD + 1e-5f);
    }
    float *o = x + (int64_t)row*GL_EMBD + threadIdx.x*8;
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = v[i]*f;
}
static __global__ void gl_embed(const char *w, const int *tok, float *x, bool norm) {
    const int l = threadIdx.x & 31, u = threadIdx.x >> 5, row = blockIdx.x, id = tok[row];
    const char *rec = w + ((int64_t)(id >> 4)*(GL_EMBD/256) + u)*GL_REC;
    const float2 ab = gl_rec_ab(rec + GL_REC_HDR, id & 15);
    const int s = l >> 2, m = l & 3, g = id & 7, hi = (id >> 3) & 1;
    float v[8];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int wi = 2*m + e;
        const uint32_t x4 = ((const uint32_t *)rec)[((s >> 1)*32 + 4*g + (wi & 3))*4 + 2*hi + (wi >> 2)] >> (4*(s & 1));
#pragma unroll
        for (int i = 0; i < 4; ++i) v[4*e + i] = ab.x*(float)((x4 >> (8*i)) & 15) - ab.y;
    }
    gl_embed_out(v, x, row, norm);
}
// BF16 rows, in the memory of the card or, over the bus, in that of the host: 13 KB a token.
static __global__ void gl_embed_bf16(const uint4 *w, const int *tok, float *x, bool norm) {
    const uint4 r = w[(int64_t)tok[blockIdx.x]*(GL_EMBD/8) + threadIdx.x];
    const uint32_t b[4] = {r.x, r.y, r.z, r.w};
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __uint_as_float(i & 1 ? b[i >> 1] & 0xFFFF0000u : b[i >> 1] << 16);
    gl_embed_out(v, x, blockIdx.x, norm);
}

struct gl_cells { char *kv, *prov; int bytes, mask; };     // bytes of a cell (all KV heads)

// Accepted rows of a decode pass become committed cells.  Block: one K or V array.
static __global__ void gl_commit(const gl_cells *c, const gl_params *p) {
    const gl_cells a = c[blockIdx.x];
    const int n = p->n_acc;
    for (int i = threadIdx.x; i < n*(a.bytes/4); i += blockDim.x) {
        const int r = i/(a.bytes/4), o = i%(a.bytes/4);
        ((uint32_t *)(a.kv + (int64_t)((p->pos_acc + r) & a.mask)*a.bytes))[o] = ((const uint32_t *)(a.prov + (int64_t)p->acc[r]*a.bytes))[o];
    }
}
