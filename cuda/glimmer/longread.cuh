// Attention of a large batch over a long global cache: INT8 products on keys and values prepared once per batch.
//
// Derived from the dense INT8 attention of our llama.cpp branch (ggml-cuda/fattn-int8.cu, MIT license).
// Copyright (c) 2023-2026 The ggml authors, see licenses/.  Here the keys are taken by segments and the running
// softmax goes from one to the next, so the scratch memory does not grow with the context.
//
// score = Q (s8) x K^T (s8), softmax in FP32, P (u8) x V (s8), one scale per vector.  A warp: a query of 16 heads.
// The card is at its power limit here: the time follows the bytes moved and the instructions around the products.  So 12 warps
// share the keys through shared memory, blocks go through them together to share the cache, and the softmax has no maximum per tile.
#pragma once
#include "read.cuh"
#include "attention.cuh"
#include "longsplit.cuh"

#define GL_LT     64            // keys of a tile
#define GL_LSEG   131072        // keys of a segment, half of them with small buffers
#ifndef GL_AMD
#define GL_LNT    2             // tiles of a stage
#else
#define GL_LNT    1             // a Radeon has 64 KiB for a block
#endif
#define GL_LMAGIC 12582912.0f   // 1.5*2^23: an int within 2^22 added to its bits is the float GL_LMAGIC + int

// Fragments in reading order, per tile:
//   K [g < 8][s < 4]  [lane 4*r+c][2]: key 16*(g/2) + 4*(r/2) + 2*(g%2) + r%2, dims 32*s + 16*b + 4*c ..+3
//   V [g < 16][s < 2] [lane 4*r+c][2]: dim 8*g + r, keys 32*s + 16*b + 4*c ..+3
// The order of the keys gives thread c the keys 4c..4c+3 of each group of 16 in both products.
struct gl_long {
    uint32_t *k, *v;            // [kv head][tile][GL_LT*32]
    float    *sk, *sv;          // [kv head][key]
    float    *sum;              // [block][GL_LQ][16 heads][128], unnormalised
    int      seg;               // keys of a segment
    float2   *ms;               // [block][GL_LQ][16 heads] {reference, sum of 2^(score - reference)}, scores in powers of two
};
struct gl_ltile { uint2 k[32][32], v[32][32]; float4 sk[16], sv[16]; };     // 64 keys in shared memory


// Block: 32 keys of a KV head, keys (V = 0) or values.
template <bool V>
static __global__ void gl_long_prepare(const char *src, gl_long a, int first, int n) {
    __shared__ uint32_t tmp[32][33];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, h = blockIdx.y, k0 = blockIdx.x*32;
    uint32_t *dst = (V ? a.v : a.k) + (int64_t)h*a.seg*32;
    float *scale = (V ? a.sv : a.sk) + (int64_t)h*a.seg;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int kl = warp + 8*i, key = k0 + kl;
        float x[4] = {0, 0, 0, 0};
        if (key < n) {
            const uint32_t *b = (const uint32_t *)(src + ((int64_t)(first + key)*2 + h)*GL_Q4V) + 5*(lane >> 3);
            const float2 dm = gl_f2(b[0]);
            const uint32_t w = b[1 + ((lane & 7) >> 1)] >> (16*(lane & 1));
#pragma unroll
            for (int u = 0; u < 4; ++u) x[u] = dm.x*(float)((w >> (4*u)) & 15) + dm.y;
        }
        const float m = gl_lane_max<32>(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))));
        const float inv = m > 0.0f ? 127.0f/m : 0.0f;
        uint32_t p = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) p |= ((uint32_t)max(-127, min(127, __float2int_rn(x[u]*inv))) & 0xFF) << (8*u);
        if (lane == 0) scale[key] = m/127.0f*(V ? 1.0f : 0.08838834764831845f*1.4426950408889634f);
        if (V) tmp[kl][lane] = p;
        else {
            const int kt = key % GL_LT, q = kt & 15, g = 2*(kt >> 4) + ((q & 3) >> 1), r = 2*(q >> 2) + (q & 1);
            dst[(int64_t)(key/GL_LT)*(GL_LT*32) + ((g*4 + (lane >> 3))*32 + 4*r + (lane & 3))*2 + ((lane & 7) >> 2)] = p;
        }
    }
    if (!V) return;
    __syncthreads();
    const int g = threadIdx.x >> 4, l0 = (threadIdx.x & 15)*2;      // 16 bytes per thread: two lanes of a fragment
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int l = l0 + (i >> 1), dim = 8*g + (l >> 2), k = 16*(i & 1) + 4*(l & 3);
        o[i] = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) o[i] |= ((tmp[k + j][dim >> 2] >> (8*(dim & 3))) & 0xFF) << (8*j);
    }
    *(uint4 *)(dst + (int64_t)(k0/GL_LT)*(GL_LT*32) + ((g*2 + (k0 % GL_LT)/32)*32 + l0)*2) = make_uint4(o[0], o[1], o[2], o[3]);
}

#ifndef GL_AMD
template <bool US> static __device__ __forceinline__ void gl_mma_i8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint2 b) {
    if (US) asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y));
    else asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y));
}
static __device__ __forceinline__ float gl_ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
#else                       // Radeon: rocm/glimmer
template <bool US> static __device__ __forceinline__ void gl_mma_i8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint2 b) {
    if (US) gla_tensor_u8(d, a0, a1, a2, a3, b.x, b.y); else gla_tensor_i8(d, a0, a1, a2, a3, b.x, b.y);
}
static __device__ __forceinline__ float gl_ex2(float x) { return exp2f(x); }
#endif
static constexpr float gl_dither(int i) {       // 2^15 + frac((i + 0.5)*phi) on 7 bits, below 1 - 1/128
    return 32768.0f + (float)(int)(((i + 0.5)*0.6180339887498949 - (int)((i + 0.5)*0.6180339887498949))*127.0)/128.0f;
}
template <int I> struct gl_dith { static constexpr float v = gl_dither(I); };

// first: position of the segment, n: its keys.
static __global__ void __launch_bounds__(GL_LQ*32, 1) gl_long_attn(const uint32_t *qf, const gl_long a, const gl_params *p, const gl_lwork wk, int nq, int first, int n) {
    constexpr int T = GL_LT, NT = GL_LNT, IMAGIC = 0x4B400000;
    extern __shared__ __align__(16) char smem[];
    gl_ltile *const st = (gl_ltile *)smem;                          // two stages of NT tiles
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3, nt = (n + T - 1)/T;
    const gl_lpart P = gl_long_part(wk, blockIdx.x);
    const int h = P.line/(wk.lines/2), q = P.line % (wk.lines/2)*GL_LQ + warp, t0 = nt*P.i/P.k, t1 = nt*(P.i + 1)/P.k;
    const int nv = q < nq ? min(n, p->pos0 + q + 1 - first) : 0;    // keys of the segment that this query sees
    const int64_t row = ((int64_t)blockIdx.x*GL_LQ + warp)*16 + r;
    const uint4 *const gk = (const uint4 *)(a.k + (int64_t)h*a.seg*32), *const gv = (const uint4 *)(a.v + (int64_t)h*a.seg*32);
    const float4 *const gsk = (const float4 *)(a.sk + (int64_t)h*a.seg), *const gsv = (const float4 *)(a.sv + (int64_t)h*a.seg);
    const auto load = [&](int t) {
        if (t >= t1) return;
        gl_ltile &d = st[(t - t0) % (2*NT)];
        const auto cp = [](void *to, const void *from) { gl_cp16((uint32_t)__cvta_generic_to_shared(to), from); };
#pragma unroll
        for (int i = 0; i < T*16; i += GL_LQ*32) if (i + tid < T*16) {
            const int j = i + tid;                                  // the keys, then the values: one copy, no branch
            cp((uint4 *)d.k + j, (j < T*8 ? gk : gv - T*8) + (int64_t)t*(T*8) + j);
        }
        if (tid < 16) cp(d.sk + tid, gsk + t*(T/4) + tid); else if (tid < 32) cp(d.sv + tid - 16, gsv + t*(T/4) + tid - 16);
    };
    uint32_t qw[4][4];
    // Scores are taken from a reference, off = -reference, that only follows the largest one from far.
    float sq[2], off[2], sum[2], o[16][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint2 *src = (const uint2 *)(qf + ((int64_t)q*GL_QDIM + (16*h + r + 8*i)*128)/2) + c;
        float x[8][4], m = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint2 w = q < nq ? src[4*j] : make_uint2(0, 0);
            const float2 u = gl_f2(w.x), v = gl_f2(w.y);
            x[j][0] = u.x; x[j][1] = u.y; x[j][2] = v.x; x[j][3] = v.y;
            m = fmaxf(m, fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(v.x), fabsf(v.y))));
        }
        m = gl_lane_max<4>(m);
        const bool ok = m > 1e-30f;
        const float inv = ok ? 127.0f/m : 0.0f;
        sq[i] = ok ? m/127.0f : 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t w = 0;
#pragma unroll
            for (int u = 0; u < 4; ++u) w |= ((uint32_t)__float2int_rn(x[j][u]*inv) & 0xFF) << (8*u);
            qw[j >> 1][i + 2*(j & 1)] = w;
        }
        const float2 s = first ? a.ms[row + 8*i] : make_float2(0.0f, 0.0f);     // state left by the segment before
        const bool on = s.y > 0.0f;
        off[i] = on ? -s.x : INFINITY; sum[i] = on && !c ? s.y : 0.0f;          // summed over the 4 lanes at the end
#pragma unroll
        for (int g = 0; g < 16; ++g) { const float2 x = on ? *(const float2 *)(a.sum + (row + 8*i)*128 + 8*g + 2*c) : make_float2(0.0f, 0.0f); o[g][2*i] = x.x; o[g][2*i + 1] = x.y; }
    }
    // Weights of the keys of a tile, in bytes.  The careful form hides the keys after the query and moves the reference to the
    // maximum of the tile; the other one gives up when a score is far above the reference, or when there is none yet.
    const auto weights = [&](const gl_ltile &d, int t, auto careful, uint32_t (&w)[2][4], float (&sp)[2]) {
        constexpr bool CARE = decltype(careful)::value;
        int x[8][4];
#pragma unroll
        for (int g = 0; g < 8; ++g) x[g][0] = x[g][1] = x[g][2] = x[g][3] = IMAGIC;
#pragma unroll
        for (int s = 0; s < 4; ++s)
#pragma unroll
            for (int g = 0; g < 8; ++g) { if (!(g & 3)) GL_ORDER(); gl_mma_i8<false>(x[g], qw[s][0], qw[s][1], qw[s][2], qw[s][3], d.k[g*4 + s][lane]); GL_NOW(x[g][0]); GL_NOW(x[g][1]); GL_NOW(x[g][2]); GL_NOW(x[g][3]); }
        float y[2][4][4], mt[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float4 s4 = d.sk[u*4 + c];
            const float s[4] = {s4.x, s4.y, s4.z, s4.w};
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    y[i][u][j] = fmaf(__int_as_float(x[2*u + (j >> 1)][2*i + (j & 1)]), s[j], -GL_LMAGIC*s[j]);
                    if constexpr (CARE) { y[i][u][j] = t*T + 16*u + 4*c + j < nv ? y[i][u][j]*sq[i] : -1e30f; mt[i] = fmaxf(mt[i], y[i][u][j]); }
                }
        }
        if constexpr (CARE) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                mt[i] = gl_lane_max<4>(mt[i]);
                if (mt[i] > -off[i]) {
                    const float f = gl_ex2(-off[i] - mt[i]);
                    off[i] = -mt[i]; sum[i] *= f;
#pragma unroll
                    for (int g = 0; g < 16; ++g) { o[g][2*i] *= f; o[g][2*i + 1] *= f; }
                }
            }
        }
        float z[2] = {0.0f, 0.0f}, ts[2] = {0.0f, 0.0f};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float4 s4 = d.sv[u*4 + c];
            const float s[4] = {s4.x, s4.y, s4.z, s4.w};
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float e = gl_ex2(CARE ? y[i][u][j] + off[i] : fmaf(y[i][u][j], sq[i], off[i]));
                    ts[i] += e; y[i][u][j] = e*s[j]; z[i] = fmaxf(z[i], y[i][u][j]);
                }
        }
        if (!CARE && __any_sync(0xFFFFFFFFu, !(ts[0] < 1e6f && ts[1] < 1e6f))) return false;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sum[i] += ts[i];
            z[i] = gl_lane_max<4>(z[i]);
            const bool ok = z[i] > 1e-30f;
            const float inv = ok ? 255.0f/z[i] : 0.0f;
            sp[i] = ok ? z[i]*(1.0f/255.0f) : 0.0f;
            // the byte sits at bits 8..15 of the float 2^15 + value + dither
#ifndef GL_AMD
#define GL_B(u, j) __float_as_uint(__fmaf_rz(y[i][u][j], inv, gl_dith<4*(u) + (j)>::v))
#define GL_P(u) w[i][u] = __byte_perm(__byte_perm(GL_B(u, 0), GL_B(u, 1), 0x0051), __byte_perm(GL_B(u, 2), GL_B(u, 3), 0x0051), 0x5410);
#else                       // Radeon: a conversion cuts, without a change of the rounding mode
#define GL_B(u, j) (uint32_t)fmaf(y[i][u][j], inv, gl_dith<4*(u) + (j)>::v - 32768.0f)
#define GL_P(u) w[i][u] = GL_B(u, 0) | GL_B(u, 1) << 8 | GL_B(u, 2) << 16 | GL_B(u, 3) << 24;
#endif
            GL_P(0) GL_P(1) GL_P(2) GL_P(3)
#undef GL_P
#undef GL_B
        }
        return true;
    };
#pragma unroll
    for (int i = 0; i < NT; ++i) load(t0 + i);
    gl_cp_commit();
#pragma unroll 1
    for (int t = t0; t < t1; ++t) {
        if ((t - t0) % NT == 0) {
            gl_cp_wait<0>();
            __syncthreads();
#pragma unroll
            for (int i = 0; i < NT; ++i) load(t + NT + i);
            gl_cp_commit();
        }
        if (t*T >= nv) continue;
        const gl_ltile &d = st[(t - t0) % (2*NT)];
        uint32_t w[2][4];
        float sp[2];
        if ((t + 1)*T > nv || !weights(d, t, std::false_type{}, w, sp)) weights(d, t, std::true_type{}, w, sp);
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            int b[4] = {IMAGIC, IMAGIC, IMAGIC, IMAGIC};
            GL_ORDER();
#pragma unroll
            for (int s = 0; s < 2; ++s) gl_mma_i8<true>(b, w[0][2*s], w[1][2*s], w[0][2*s + 1], w[1][2*s + 1], d.v[g*2 + s][lane]);
#pragma unroll
            for (int j = 0; j < 4; ++j) { o[g][j] = fmaf(__int_as_float(b[j]) - GL_LMAGIC, sp[j >> 1], o[g][j]); GL_NOW(o[g][j]); }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float s = gl_lane_sum<4>(sum[i]);
#pragma unroll
        for (int g = 0; g < 16; ++g) *(float2 *)(a.sum + (row + 8*i)*128 + 8*g + 2*c) = make_float2(o[g][2*i], o[g][2*i + 1]);
        if (c == 0) a.ms[row + 8*i] = make_float2(-off[i], s);
    }
}

// Joins the parts of the lines in the format of gl_attn, one split.  A block is a row, a warp a head of 4 values per lane.
static __global__ void gl_long_join(const gl_long a, uint32_t *out, float2 *ms, const gl_lwork wk) {
    const int q = blockIdx.x, hd = threadIdx.x >> 5, l = threadIdx.x & 31, line = (hd >> 4)*(wk.lines/2) + q/GL_LQ;
    const int b0 = gl_long_first(wk, line), b1 = gl_long_first(wk, line + 1);
    const auto at = [&](int b) { return ((int64_t)b*GL_LQ + q % GL_LQ)*16 + (hd & 15); };
    float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
    float mx = -INFINITY, sum = 0.0f;
    for (int b = b0; b < b1; ++b) { const float2 x = a.ms[at(b)]; if (x.y > 0.0f) mx = fmaxf(mx, x.x); }
    for (int b = b0; b < b1; ++b) {
        const float2 x = a.ms[at(b)];
        if (!(x.y > 0.0f)) continue;
        const float f = gl_ex2(x.x - mx);
        const float4 u = ((const float4 *)(a.sum + at(b)*128))[l];
        v.x += f*u.x; v.y += f*u.y; v.z += f*u.z; v.w += f*u.w; sum += f*x.y;
    }
    const float inv = 1.0f/sum;
    ((uint2 *)(out + ((int64_t)q*GL_NHEAD + hd)*64))[l] = make_uint2(gl_h2(v.x*inv, v.y*inv), gl_h2(v.z*inv, v.w*inv));
    if (l == 0) ms[(int64_t)q*GL_NHEAD + hd] = make_float2(mx*0.6931471805599453f, sum);
}
