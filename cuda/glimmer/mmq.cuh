// INT8 matrix products with packed Q4_K weights (see layout.cuh for formats and licence).
#pragma once
#include "layout.cuh"

#ifndef GL_AMD
static __device__ __forceinline__ void gl_mma_i8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int b0, int b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ void gl_cp16(uint32_t dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(dst), "l"(src));
}
static __device__ __forceinline__ void gl_cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int n> static __device__ __forceinline__ void gl_cp_wait() { asm volatile("cp.async.wait_group %0;" : : "n"(n)); }
#else                       // Radeon: rocm/glimmer
#include "../../rocm/glimmer/tensor.cuh"
static __device__ __forceinline__ void gl_mma_i8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int b0, int b1) { gla_tensor_i8(c, a0, a1, a2, a3, b0, b1); }
static __device__ __forceinline__ void gl_cp16(uint32_t dst, const void *src) { gla_copy16(dst, src); }
static __device__ __forceinline__ void gl_cp_commit() {}
template <int n> static __device__ __forceinline__ void gl_cp_wait() {}
#endif
#define GL_WARP_SYNC() __syncwarp()

static __device__ __forceinline__ float gl_silu(float x) { return x/(1.0f + expf(-x)); }

struct gl_seg  { const char *w; float *dst; int ntiles; };
struct gl_mats {
    gl_seg s[10]; int nseg; const char *gate; const int4 *y; int nunits;
    int4 *yo; float *part; int *cnt;    // gl_glu: activations written, d*q sums of the sub-blocks, blocks done per unit
    float *cmax;                        // gl_share: maxima of the chunks of 64 rows, [col][chunk]
};

// NC groups of 8 columns.  A block computes NMT tiles of 16 rows, its NW warps split the units of 256 columns.
// Each warp keeps NS-1 stages of NU units in flight; BPS: blocks that must fit in an SM (bounds the registers).
// Several matrices with the same input share one launch (segments).  GLU: the first half of the
// tiles is the up matrix, the second the gate, the block writes silu(gate)*up.
template <int NMT, int NU, bool GLU, int NW = 4, int NS = 2, int BPS = 2, int NC = GL_TCG>
static __global__ void __launch_bounds__(NW*32, BPS) gl_few(const gl_mats a) {
    constexpr int BYTES = NMT*NU*GL_REC;
    __shared__ __align__(16) char ring[NW*NS*BYTES];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;

    int tile = blockIdx.x*(GLU ? NMT/2 : NMT), sg = 0;
    while (sg < a.nseg - 1 && tile >= a.s[sg].ntiles) tile -= a.s[sg++].ntiles;
    const char *w = a.s[sg].w;
    float *dst    = a.s[sg].dst;
    const int64_t nrows = (int64_t)a.s[sg].ntiles*16;
    const int nunits = a.nunits;

    char *my = ring + warp*NS*BYTES;
    const auto load = [&](int stage, int u0) {
        const uint32_t base = (uint32_t)__cvta_generic_to_shared(my + stage*BYTES);
#pragma unroll
        for (int m = 0; m < NMT; ++m) {
            const char *src = GLU ? (m >= NMT/2 ? a.gate : w) + ((int64_t)(tile + m % (NMT/2))*nunits + u0)*GL_REC
                                  : w + ((int64_t)(tile + m)*nunits + u0)*GL_REC;
#pragma unroll
            for (int i = 0; i < NU*GL_REC/16; i += 32) {
                const int c = i + lane;
                if (c < NU*GL_REC/16) gl_cp16(base + m*NU*GL_REC + 16*c, src + 16*c);
            }
        }
    };
    float sum[NMT][NC][4] = {};
    const int u_first = warp*NU, u_step = NW*NU;
#pragma unroll
    for (int i = 0; i < NS - 1; ++i) {
        if (u_first + i*u_step < nunits) load(i, u_first + i*u_step);
        gl_cp_commit();
    }

    int4 q[NU][NC][4]; uint4 s[NU][NC][2]; float2 ys[NU][NC];
    const auto ld = [&](int k, int u) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int4 *y = a.y + (u*GL_CG + c)*GL_Y_INT4;
#pragma unroll
            for (int j = 0; j < 4; ++j) q[k][c][j] = y[j*32 + lane];
            s[k][c][0] = ((const uint4 *)(y + 128))[2*t]; s[k][c][1] = ((const uint4 *)(y + 128))[2*t + 1];
            ys[k][c] = ((const float2 *)(y + 136))[t];
        }
    };
    if (u_first < nunits) {
#pragma unroll
        for (int k = 0; k < NU; ++k) ld(k, u_first + k);
    }

    for (int it = 0, u0 = u_first; u0 < nunits; ++it, u0 += u_step) {
        if (u0 + (NS - 1)*u_step < nunits) load((it + NS - 1) % NS, u0 + (NS - 1)*u_step);
        gl_cp_commit();
        gl_cp_wait<NS - 1>();
        GL_WARP_SYNC();
        const char *xs = my + (it % NS)*BYTES;
#pragma unroll
        for (int k = 0; k < NU; ++k) {
#pragma unroll
            for (int m = 0; m < NMT; ++m) {
                const char *rec = xs + (m*NU + k)*GL_REC;
                float acc[NC][4] = {};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 x = ((const uint4 *)rec)[j*32 + lane];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const uint32_t a0 = (x.x >> (4*e)) & 0x0F0F0F0F, a2 = (x.y >> (4*e)) & 0x0F0F0F0F;
                        const uint32_t a1 = (x.z >> (4*e)) & 0x0F0F0F0F, a3 = (x.w >> (4*e)) & 0x0F0F0F0F;
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            int C[4] = {0, 0, 0, 0};
                            gl_mma_i8(C, a0, a1, a2, a3, e ? q[k][c][j].z : q[k][c][j].x, e ? q[k][c][j].w : q[k][c][j].y);
                            const uint4 sq = s[k][c][j >> 1];
                            const uint32_t sw = j & 1 ? (e ? sq.w : sq.z) : (e ? sq.y : sq.x);
                            const float2 d = __half22float2(*(const half2 *)&sw);
                            acc[c][0] += d.x*(float)C[0]; acc[c][1] += d.y*(float)C[1];
                            acc[c][2] += d.x*(float)C[2]; acc[c][3] += d.y*(float)C[3];
                        }
                    }
                }
                float2 r0 = gl_rec_ab(rec + GL_REC_HDR, g), r1 = gl_rec_ab(rec + GL_REC_HDR, g + 8);
                r0.x *= 1.0f/GL_DUP; r1.x *= 1.0f/GL_DUP;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    sum[m][c][0] += r0.x*acc[c][0] - r0.y*ys[k][c].x;
                    sum[m][c][1] += r0.x*acc[c][1] - r0.y*ys[k][c].y;
                    sum[m][c][2] += r1.x*acc[c][2] - r1.y*ys[k][c].x;
                    sum[m][c][3] += r1.x*acc[c][3] - r1.y*ys[k][c].y;
                }
            }
            if (u0 + u_step < nunits) ld(k, u0 + u_step + k);
        }
        GL_WARP_SYNC();
    }
    __syncthreads();
    constexpr int NSUM = NMT*NC*4;
    float *fl = &sum[0][0][0], *buf = (float *)ring;
    if (warp) {
#pragma unroll
        for (int i = 0; i < NSUM; ++i) buf[((warp - 1)*NSUM + i)*32 + lane] = fl[i];
    }
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int wi = 0; wi < NW - 1; ++wi)
#pragma unroll
        for (int i = 0; i < NSUM; ++i) fl[i] += buf[(wi*NSUM + i)*32 + lane];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int64_t col = c*8 + 2*t + (l & 1);
            const int row = tile*16 + g + 8*(l >> 1);
            if constexpr (GLU) {
#pragma unroll
                for (int m = 0; m < NMT/2; ++m) dst[col*nrows + row + 16*m] = gl_silu(sum[m + NMT/2][c][l])*sum[m][c][l];
            } else {
#pragma unroll
                for (int m = 0; m < NMT; ++m) dst[col*nrows + row + 16*m] = sum[m][c][l];
            }
        }
}

// End of gl_glu: silu(gate)*up of the 32 rows of two warps, quantised for the down matrix.  smem: NP*NC*8*32 floats,
// np pairs of warps in a block.
template <int NC>
static __device__ __forceinline__ void gl_glu_out(const gl_mats &a, const float (&sum)[2][NC][4], void *smem0, int np = 1) {
    const int pair = threadIdx.x >> 6, sub = blockIdx.x*np + pair, tid = threadIdx.x & 63;
    void *const smem = (float *)smem0 + pair*NC*8*32;
    const int warp = tid >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    float *const z = (float *)smem;             // [col][row]
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int l = 0; l < 4; ++l)
            z[(c*8 + 2*t + (l & 1))*32 + warp*16 + g + 8*(l >> 1)] = gl_silu(sum[1][c][l])*sum[0][c][l];
    __syncthreads();
    // 8 lanes: 32 values of a column, 4 each; same arithmetic as gl_quant_few
    const int k = tid >> 3, w = tid & 7, unit = sub >> 3, sb = sub & 7;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float4 v = *(const float4 *)(z + (c*8 + k)*32 + 4*w);
        const float mx = gl_lane_max<8>(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        const half dh = __float2half_rn(mx*(GL_DUP/127.0f));
        const float d = __half2float(dh)*(1.0f/GL_DUP), inv = d == 0.0f ? 0.0f : 1.0f/d;
        const auto qz = [&](float x) { return max(-127, min(127, (int)roundf(x*inv))); };
        const int q0 = qz(v.x), q1 = qz(v.y), q2 = qz(v.z), q3 = qz(v.w);
        const float isum = gl_lane_sum<8>((float)(q0 + q1 + q2 + q3));
        int4 *yg = a.yo + (unit*GL_CG + c)*GL_Y_INT4;
        ((uint32_t *)(yg + (sb >> 1)*32 + 4*k + (w & 3)))[2*(sb & 1) + (w >> 2)] = gl_pack4(q0, q1, q2, q3);
        if (w == 0) {
            ((half *)(yg + 128 + 2*(k >> 1)))[2*sb + (k & 1)] = dh;
            a.part[(unit*GL_CG*8 + c*8 + k)*8 + sb] = d*isum;
        }
    }
    __threadfence();
    __syncthreads();
    int *seen = (int *)smem;
    if (tid == 0) *seen = atomicAdd(a.cnt + unit, 1);
    __syncthreads();
    if ((*seen & 7) != 7) return;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float p = ((const volatile float *)a.part)[(unit*GL_CG*8 + c*8 + k)*8 + w];
        const float tot = gl_lane_sum<8>(p);
        if (w == 0) ((float *)(a.yo + (unit*GL_CG + c)*GL_Y_INT4 + 136))[k] = tot;
    }
}

// The feed-forward up and gate matrices, silu(gate)*up, quantised in place for the down matrix.  A block computes
// 32 rows, one sub-block of the activations, each of its two warps 16 rows of both matrices over all the units.
// The sum of a unit needs its 8 sub-blocks: the last block to finish adds them, always in the same order.
template <int NC = GL_TCG>
static __global__ void __launch_bounds__(64, 4) gl_glu(const gl_mats a) {
    constexpr int NS = 2;
    __shared__ __align__(16) char wr[2][NS][2*GL_REC];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int nunits = a.nunits;
    const int64_t tile = blockIdx.x*2 + warp;
    const auto load = [&](int stage, int u) {
        const uint32_t base = (uint32_t)__cvta_generic_to_shared(wr[warp][stage]);
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const char *src = (m ? a.gate : a.s[0].w) + (tile*nunits + u)*GL_REC;
#pragma unroll
            for (int i = 0; i < GL_REC/16; i += 32) {
                const int c = i + lane;
                if (c < GL_REC/16) gl_cp16(base + m*GL_REC + 16*c, src + 16*c);
            }
        }
    };
    int4 q[NC][4]; uint4 s[NC][2]; float2 ys[NC];
    const auto ld = [&](int u) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int4 *y = a.y + (u*GL_CG + c)*GL_Y_INT4;
#pragma unroll
            for (int j = 0; j < 4; ++j) q[c][j] = y[j*32 + lane];
            s[c][0] = ((const uint4 *)(y + 128))[2*t]; s[c][1] = ((const uint4 *)(y + 128))[2*t + 1];
            ys[c] = ((const float2 *)(y + 136))[t];
        }
    };
    float sum[2][NC][4] = {};
    load(0, 0); gl_cp_commit(); ld(0);
    for (int u = 0; u < nunits; ++u) {
        if (u + 1 < nunits) load((u + 1) & 1, u + 1);
        gl_cp_commit();
        gl_cp_wait<NS - 1>();
        GL_WARP_SYNC();
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const char *rec = wr[warp][u & 1] + m*GL_REC;
            float acc[NC][4] = {};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 x = ((const uint4 *)rec)[j*32 + lane];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const uint32_t a0 = (x.x >> (4*e)) & 0x0F0F0F0F, a2 = (x.y >> (4*e)) & 0x0F0F0F0F;
                    const uint32_t a1 = (x.z >> (4*e)) & 0x0F0F0F0F, a3 = (x.w >> (4*e)) & 0x0F0F0F0F;
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        int C[4] = {0, 0, 0, 0};
                        gl_mma_i8(C, a0, a1, a2, a3, e ? q[c][j].z : q[c][j].x, e ? q[c][j].w : q[c][j].y);
                        const uint4 sq = s[c][j >> 1];
                        const uint32_t sw = j & 1 ? (e ? sq.w : sq.z) : (e ? sq.y : sq.x);
                        const float2 d = __half22float2(*(const half2 *)&sw);
                        acc[c][0] += d.x*(float)C[0]; acc[c][1] += d.y*(float)C[1];
                        acc[c][2] += d.x*(float)C[2]; acc[c][3] += d.y*(float)C[3];
                    }
                }
            }
            float2 r0 = gl_rec_ab(rec + GL_REC_HDR, g), r1 = gl_rec_ab(rec + GL_REC_HDR, g + 8);
            r0.x *= 1.0f/GL_DUP; r1.x *= 1.0f/GL_DUP;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                sum[m][c][0] += r0.x*acc[c][0] - r0.y*ys[c].x;
                sum[m][c][1] += r0.x*acc[c][1] - r0.y*ys[c].y;
                sum[m][c][2] += r1.x*acc[c][2] - r1.y*ys[c].x;
                sum[m][c][3] += r1.x*acc[c][3] - r1.y*ys[c].y;
            }
        }
        if (u + 1 < nunits) ld(u + 1);
        GL_WARP_SYNC();
    }
    __syncthreads();
    gl_glu_out<NC>(a, sum, wr);
}

// Same products, other split: a warp computes its own two tiles over all the units, and the block reads the
// activations of a unit once, into shared memory.  With 24 columns they weigh more than two tiles of weights,
// so this takes that traffic off the L2.  For the head: also the maxima of the chunks of 64 rows.
// P8: plain Q4_K records, a.part has the sums of the sub-blocks (see gl_few8).
template <int NC, bool P8> struct gl_share_mem {
    static constexpr int NW = 4, NS = 2, REC = P8 ? GL_REC8 : GL_REC;
    char w[NS][NW][2][REC]; int4 y[NS][NC*GL_Y_INT4]; float sub[NS][P8 ? NC*64 : 4];
};
template <int NC = GL_TCG, bool P8 = false>
static __global__ void __launch_bounds__(128, 2) gl_share(const gl_mats a) {
    typedef gl_share_mem<NC, P8> mem;
    constexpr int NMT = 2, NW = mem::NW, NS = mem::NS, REC = mem::REC;
    extern __shared__ __align__(16) char smem[];
    mem &M = *(mem *)smem;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, nunits = a.nunits;
    const int tile = (blockIdx.x*NW + warp)*NMT;
    const bool on = tile < a.s[0].ntiles;
    const char *const w = a.s[0].w;
    float *const dst = a.s[0].dst;
    const int64_t nrows = (int64_t)a.s[0].ntiles*16;
    const auto adr = [](const void *p) { return (uint32_t)__cvta_generic_to_shared(p); };

    const auto load = [&](int stage, int u) {
        if (on) {
#pragma unroll
            for (int m = 0; m < NMT; ++m) {
                const char *src = w + ((int64_t)(tile + m)*nunits + u)*REC;
#pragma unroll
                for (int i = 0; i < REC/16; i += 32) if (i + lane < REC/16) gl_cp16(adr(M.w[stage][warp][m]) + 16*(i + lane), src + 16*(i + lane));
            }
        }
#pragma unroll
        for (int c = threadIdx.x; c < NC*GL_Y_INT4; c += NW*32) gl_cp16(adr(&M.y[stage][c]), a.y + u*GL_CG*GL_Y_INT4 + c);
        if (P8 && threadIdx.x < NC*16) gl_cp16(adr(&M.sub[stage][threadIdx.x*4]), a.part + (int64_t)u*GL_CG*64 + threadIdx.x*4);
    };
    float sum[NMT][NC][4] = {};
#pragma unroll
    for (int i = 0; i < NS - 1; ++i) { load(i, i); gl_cp_commit(); }

    for (int u = 0; u < nunits; ++u) {
        if (u + NS - 1 < nunits) load((u + NS - 1) % NS, u + NS - 1);
        gl_cp_commit();
        gl_cp_wait<NS - 1>();
        __syncthreads();
        const int st = u % NS;
        const int4 *y = M.y[st];
        uint4 s[NC][2]; float2 ys[NC];
        float acc[NMT][NC][4] = {};
        gl_hdr8 h[NMT][2];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int4 *yc = y + c*GL_Y_INT4;
            s[c][0] = ((const uint4 *)(yc + 128))[2*t]; s[c][1] = ((const uint4 *)(yc + 128))[2*t + 1];
            if (!P8) ys[c] = ((const float2 *)(yc + 136))[t];
        }
#pragma unroll
        for (int m = 0; m < (P8 ? NMT : 0); ++m)
#pragma unroll
            for (int i = 0; i < 2; ++i) h[m][i] = gl_rec_hdr8(M.w[st][warp][m] + GL_REC_HDR, g + 8*i);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int4 q[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) q[c] = y[c*GL_Y_INT4 + j*32 + lane];
#pragma unroll
            for (int m = 0; m < NMT; ++m) {
                const uint4 x = ((const uint4 *)M.w[st][warp][m])[j*32 + lane];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const uint32_t a0 = (x.x >> (4*e)) & 0x0F0F0F0F, a2 = (x.y >> (4*e)) & 0x0F0F0F0F;
                    const uint32_t a1 = (x.z >> (4*e)) & 0x0F0F0F0F, a3 = (x.w >> (4*e)) & 0x0F0F0F0F;
                    const int sb = 2*j + e;
                    float k[2], n[2];           // d*scale, exact, and dmin*min of the two rows
#pragma unroll
                    for (int i = 0; i < (P8 ? 2 : 0); ++i) { k[i] = h[m][i].dm.x*(1.0f/GL_DUP)*(float)gl_byte(h[m][i].sc, sb); n[i] = h[m][i].dm.y*(float)gl_byte(h[m][i].mn, sb); }
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        int C[4] = {0, 0, 0, 0};
                        gl_mma_i8(C, a0, a1, a2, a3, e ? q[c].z : q[c].x, e ? q[c].w : q[c].y);
                        const uint4 sq = s[c][j >> 1];
                        const uint32_t sw = j & 1 ? (e ? sq.w : sq.z) : (e ? sq.y : sq.x);
                        const float2 d = __half22float2(*(const half2 *)&sw);
                        if constexpr (P8) {
                            const float v0 = M.sub[st][c*64 + 16*t + sb], v1 = M.sub[st][c*64 + 16*t + 8 + sb];
#pragma unroll
                            for (int l = 0; l < 4; ++l) sum[m][c][l] += ((l & 1 ? d.y : d.x)*k[l >> 1])*(float)C[l] - n[l >> 1]*(l & 1 ? v1 : v0);
                        } else {
                            acc[m][c][0] += d.x*(float)C[0]; acc[m][c][1] += d.y*(float)C[1];
                            acc[m][c][2] += d.x*(float)C[2]; acc[m][c][3] += d.y*(float)C[3];
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < (P8 ? 0 : NMT); ++m) {
            const char *hdr = M.w[st][warp][m] + GL_REC_HDR;
            float2 r0 = gl_rec_ab(hdr, g), r1 = gl_rec_ab(hdr, g + 8);
            r0.x *= 1.0f/GL_DUP; r1.x *= 1.0f/GL_DUP;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                sum[m][c][0] += r0.x*acc[m][c][0] - r0.y*ys[c].x;
                sum[m][c][1] += r0.x*acc[m][c][1] - r0.y*ys[c].y;
                sum[m][c][2] += r1.x*acc[m][c][2] - r1.y*ys[c].x;
                sum[m][c][3] += r1.x*acc[m][c][3] - r1.y*ys[c].y;
            }
        }
        __syncthreads();
    }
    float *const mb = (float *)M.w[0][warp];
    if (on) {
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int l = 0; l < 4; ++l)
#pragma unroll
                for (int m = 0; m < NMT; ++m) dst[(int64_t)(c*8 + 2*t + (l & 1))*nrows + (tile + m)*16 + g + 8*(l >> 1)] = sum[m][c][l];
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float m = fmaxf(fmaxf(sum[0][c][i], sum[0][c][i + 2]), fmaxf(sum[1][c][i], sum[1][c][i + 2]));
#pragma unroll
                for (int o = 16; o >= 4; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
                if (g == 0) mb[c*8 + 2*t + i] = m;
            }
    }
    __syncthreads();                    // two warps of two tiles: a chunk
    if (on && (warp & 1) == 0 && lane < NC*8) a.cmax[(int64_t)lane*(nrows/64) + tile/4] = fmaxf(mb[lane], ((const float *)M.w[0][warp + 1])[lane]);
}

// A row of a record, as gl_read_tail loads it.
struct gl_wrow { uint32_t w[8]; float2 ab; };
static __device__ __forceinline__ void gl_load_row(gl_wrow &r, const char *rec, int lane, int row) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint2 x = ((const uint2 *)rec)[(j*32 + (lane & 31))*2 + (row >> 3)];
        r.w[2*j] = x.x; r.w[2*j + 1] = x.y;
    }
    r.ab = gl_rec_ab(rec + GL_REC_HDR, row);
}

// ---- plain Q4_K, 8 scales and 8 mins per block (GL_REC8) ------------------------------------------
// gl_few for one matrix: two tiles a block, a warp takes every second unit.  A sub-block has its own scale,
// so its products are scaled one by one, and the mins need the sums of the sub-blocks (sub, see gl_quant_few).
struct gl_few8_args { const char *w; float *dst; const int4 *y; const float *sub; int nrows, nunits; };

template <int NC> struct gl_few8_mem {
    static constexpr int NMT = 2, NW = 2, SUBS = NMT*GL_REC8, NSUB = NC*8*8/4, DS = SUBS + NSUB*16;    // tiles, sums, d
    char ring[NW][2][DS + NC*8*16];
};
template <int NC> static __device__ __forceinline__ void gl_few8_run(const gl_few8_args &a, int tile, gl_few8_mem<NC> &mem) {
    typedef gl_few8_mem<NC> M;
    constexpr int NMT = M::NMT, NW = M::NW, SUBS = M::SUBS, NSUB = M::NSUB, DS = M::DS;
    auto &ring = mem.ring;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int nunits = a.nunits;

    const auto load = [&](int stage, int u) {
        const uint32_t base = (uint32_t)__cvta_generic_to_shared(ring[warp][stage]);
#pragma unroll
        for (int m = 0; m < NMT; ++m) {
            const char *src = a.w + ((int64_t)(tile + m)*nunits + u)*GL_REC8;
#pragma unroll
            for (int i = 0; i < GL_REC8/16; i += 32) {
                const int c = i + lane;
                if (c < GL_REC8/16) gl_cp16(base + m*GL_REC8 + 16*c, src + 16*c);
            }
        }
        const char *src = (const char *)(a.sub + u*GL_CG*64);
#pragma unroll
        for (int c = 0; c < NSUB; c += 32) if (c + lane < NSUB) gl_cp16(base + SUBS + 16*(c + lane), src + 16*(c + lane));
        if (lane < NC*8) gl_cp16(base + DS + 16*lane, a.y + (u*GL_CG + (lane >> 3))*GL_Y_INT4 + 128 + (lane & 7));
    };
    int4 q[NC][4];
    const auto ld = [&](int u) {
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int j = 0; j < 4; ++j) q[c][j] = a.y[(u*GL_CG + c)*GL_Y_INT4 + j*32 + lane];
    };
    float sum[NMT][NC][4] = {};
    load(0, warp); gl_cp_commit(); ld(warp);
    for (int it = 0, u = warp; u < nunits; ++it, u += NW) {
        if (u + NW < nunits) load((it + 1) & 1, u + NW);
        gl_cp_commit();
        gl_cp_wait<1>();
        GL_WARP_SYNC();
#pragma unroll
        for (int m = 0; m < NMT; ++m) {
            const char *rec = ring[warp][it & 1] + m*GL_REC8;
            const gl_hdr8 h0 = gl_rec_hdr8(rec + GL_REC_HDR, g), h1 = gl_rec_hdr8(rec + GL_REC_HDR, g + 8);
            const float *sub = (const float *)(ring[warp][it & 1] + SUBS) + 2*t*8;   // [col][sub-block]
            const half2 *ds = (const half2 *)(ring[warp][it & 1] + DS) + t*8;               // [group][col pair][sub-block]
            float acc[NC][4] = {};
            const float d0 = h0.dm.x*(1.0f/GL_DUP), d1 = h1.dm.x*(1.0f/GL_DUP);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 x = ((const uint4 *)rec)[j*32 + lane];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const uint32_t a0 = (x.x >> (4*e)) & 0x0F0F0F0F, a2 = (x.y >> (4*e)) & 0x0F0F0F0F;
                    const uint32_t a1 = (x.z >> (4*e)) & 0x0F0F0F0F, a3 = (x.w >> (4*e)) & 0x0F0F0F0F;
                    const int sb = 2*j + e;
                    const float s0 = d0*(float)gl_byte(h0.sc, sb), s1 = d1*(float)gl_byte(h1.sc, sb);         // exact
                    const float m0 = h0.dm.y*(float)gl_byte(h0.mn, sb), m1 = h1.dm.y*(float)gl_byte(h1.mn, sb);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        int C[4] = {0, 0, 0, 0};
                        gl_mma_i8(C, a0, a1, a2, a3, e ? q[c][j].z : q[c][j].x, e ? q[c][j].w : q[c][j].y);
                        const float2 d = __half22float2(ds[c*32 + sb]);
                        const float v0 = sub[c*64 + sb], v1 = sub[c*64 + 8 + sb];
                        acc[c][0] += (d.x*s0)*(float)C[0] - m0*v0; acc[c][1] += (d.y*s0)*(float)C[1] - m0*v1;
                        acc[c][2] += (d.x*s1)*(float)C[2] - m1*v0; acc[c][3] += (d.y*s1)*(float)C[3] - m1*v1;
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c)
#pragma unroll
                for (int i = 0; i < 4; ++i) sum[m][c][i] += acc[c][i];
        }
        if (u + NW < nunits) ld(u + NW);
        GL_WARP_SYNC();
    }
    __syncthreads();
    constexpr int NSUM = NMT*NC*4;
    float *fl = &sum[0][0][0], *buf = (float *)ring;
    if (warp) {
#pragma unroll
        for (int i = 0; i < NSUM; ++i) buf[i*32 + lane] = fl[i];
    }
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int i = 0; i < NSUM; ++i) fl[i] += buf[i*32 + lane];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int l = 0; l < 4; ++l)
#pragma unroll
            for (int m = 0; m < NMT; ++m)
                a.dst[(int64_t)(c*8 + 2*t + (l & 1))*a.nrows + (tile + m)*16 + g + 8*(l >> 1)] = sum[m][c][l];
}
template <int NC = GL_TCG>
static __global__ void __launch_bounds__(64, 4) gl_few8(const gl_few8_args a) {
    __shared__ __align__(16) gl_few8_mem<NC> mem;
    gl_few8_run<NC>(a, blockIdx.x*2, mem);
}
