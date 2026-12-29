// Muse Glimmer engine: the INT8 matrix products of the wide batches (reading).
//
// A block computes 256 rows x 128 columns (GLU: 128 rows of up and of gate), a warp 32 rows x 128 columns.
// Weights and activations come through shared memory, copied ahead with cp.async.  A warp keeps the packed weights
// of a unit in registers and takes the columns 32 at a time.  Most of the power of the card goes into moving bytes
// from the L2 cache: this shape moves 8 bytes per 1000 products, a block
// of 128 x 64 moves 16.
// Plain Q4_K (P8): an activation unit has one scale, so the sub-blocks are weighted and added in integers:
// |sum of scale * products| < 2^25, |sum of min * q| < 2^21.
#pragma once
#include "mmq.cuh"

static int gl_sms = 1;          // SMs of the card

#define GL_RSEGS 10
#define GL_RCOLS 128            // columns of a block
struct gl_read_seg { const char *w; float *dst; int nrows; };      // nrows: multiple of 256
struct gl_read_args { gl_read_seg s[GL_RSEGS]; const char *gate; gl_ywide y; const uint2 *sub; int ncols; };

template <bool P8> struct gl_read_mem {
    static constexpr int NS = 3, HDR = P8 ? 16 : 6, NW = P8 ? 2 : 1;
    struct { int2 q[4][8][32]; float4 s[4][4]; uint2 sub[P8 ? 4 : 1][16]; } st[NS];     // activations: 32 columns of a unit
    uint4 w[NW][8][2][4][32], h[2][8][2][HDR];                    // weights of a unit, headers of two
};

// mins of 4 sub-blocks for lane t of 4; a variable index would send the header to the stack
static __device__ __forceinline__ uint32_t gl_min4(const gl_hdr8 &h, int t) { return t == 0 ? h.mn[0] : t == 1 ? h.mn[1] : 0; }

template <bool GLU, bool P8>
static __global__ void __launch_bounds__(256, 1) gl_read(const gl_read_args a) {
    typedef gl_read_mem<P8> mem;
    constexpr int NB = GL_RCOLS/8, NQ = NB/4, NP = 4, NS = mem::NS, HDR = mem::HDR, REC = P8 ? GL_REC8 : GL_REC, RT = GLU ? 16 : 32;
    static_assert(NS <= NQ + 1, "the weights of a unit are waited for with the stage before it");
    constexpr int IMAGIC = 0x4B400000;      // 1.5*2^23: an integer below 2^22 added to it reads as a float
    extern __shared__ __align__(16) char smem[];
    mem &M = *(mem *)smem;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int nunits = a.y.nunits, steps = nunits*NQ, ngroups = (a.ncols + 7)/8, nbc = (a.ncols + GL_RCOLS - 1)/GL_RCOLS;
    const int cb0 = blockIdx.x % nbc*NB;
    int i0 = (blockIdx.x/nbc*8 + warp)*RT, seg = 0;
    if (!GLU) while (i0 >= a.s[seg].nrows) i0 -= a.s[seg++].nrows;
    const int nrows = a.s[seg].nrows;
    const char *const p0 = a.s[seg].w + (int64_t)(i0 >> 4)*nunits*REC;
    const char *const p1 = GLU ? a.gate + (int64_t)(i0 >> 4)*nunits*REC : p0 + (int64_t)nunits*REC;
    const auto adr = [](const void *p) { return (uint32_t)__cvta_generic_to_shared(p); };
    const auto load_w = [&](int u) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            gl_cp16(adr(&M.w[u % mem::NW][warp][0][j][lane]), p0 + (int64_t)u*REC + j*512 + lane*16);
            gl_cp16(adr(&M.w[u % mem::NW][warp][1][j][lane]), p1 + (int64_t)u*REC + j*512 + lane*16);
        }
        if (lane < 2*HDR) gl_cp16(adr(M.h[u & 1][warp][0]) + 16*lane, (lane < HDR ? p0 : p1) + (int64_t)u*REC + GL_REC_HDR + 16*(lane < HDR ? lane : lane - HDR));
    };
    const auto load_q = [&](int k) {        // 4 groups of 2 KB, a warp copies half a group
        auto &d = M.st[k % NS];
        const int u = k/NQ, b = warp >> 1, cb = cb0 + k % NQ*4 + b;
        if (cb >= ngroups) return;
        const int64_t c = (int64_t)cb*nunits + u;
        const uint4 *const q = (const uint4 *)(a.y.q + c*GL_YW_INTS);
#pragma unroll
        for (int i = 0; i < 2; ++i) { const int o = ((warp & 1)*2 + i)*32 + lane; gl_cp16(adr((uint4 *)d.q[b] + o), q + o); }
        if (!(warp & 1) && lane < 4) gl_cp16(adr(&d.s[b][lane]), a.y.s + c*8 + 2*lane);
        if (P8 && (warp & 1) && lane < 8) gl_cp16(adr(&d.sub[b][2*lane]), a.sub + c*16 + 2*lane);
    };
    float f[NB][2][4] = {};
    load_w(0);
#pragma unroll
    for (int k = 0; k < NS - 1; ++k) { load_q(k); gl_cp_commit(); }
#pragma unroll 1
    for (int u = 0; u < nunits; ++u) {
        uint4 w[2][4];
        float2 r[2][2];
#pragma unroll
        for (int k4 = 0; k4 < NQ; ++k4) {
            const int k = u*NQ + k4;
            gl_cp_wait<NS - 2>();
            __syncthreads();
            if (k4 == 0) {
#pragma unroll
                for (int j = 0; j < (P8 ? 0 : 8); ++j) w[j >> 2][j & 3] = M.w[0][warp][j >> 2][j & 3][lane];
                if constexpr (!P8) {
#pragma unroll
                    for (int m = 0; m < 4; ++m) r[m >> 1][m & 1] = gl_rec_ab((const char *)M.h[u & 1][warp][m >> 1], g + 8*(m & 1));
                }
                if (u + 1 < nunits) load_w(u + 1);      // a lane reads what it copied itself
            }
            if (k + NS - 1 < steps) load_q(k + NS - 1);
            gl_cp_commit();
            if (cb0 + k4*4 >= ngroups) continue;
            const auto &d = M.st[k % NS];
            int C[NP][2][4];
            gl_hdr8 h[2][2];
            if constexpr (P8) {
#pragma unroll
                for (int m = 0; m < 4; ++m) h[m >> 1][m & 1] = gl_hdr8_of(M.h[u & 1][warp][m >> 1][g + 8*(m & 1)]);
            }
#pragma unroll
            for (int i = 0; i < NP*8; ++i) (&C[0][0][0])[i] = P8 ? 0 : IMAGIC;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                int2 B[NP];
#pragma unroll
                for (int b = 0; b < NP; ++b) B[b] = d.q[b][s][lane];
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const uint4 x = !P8 ? w[m][s >> 1] : M.w[u & 1][warp][m][s >> 1][lane]; const int sh = (s & 1)*4;
                    const uint32_t a0 = (x.x >> sh) & 0x0F0F0F0F, a1 = (x.z >> sh) & 0x0F0F0F0F, a2 = (x.y >> sh) & 0x0F0F0F0F, a3 = (x.w >> sh) & 0x0F0F0F0F;
                    if constexpr (P8) {
#pragma unroll
                        for (int b = 0; b < NP; ++b) {
                            int D[4] = {0, 0, 0, 0};
                            gl_mma_i8(D, a0, a1, a2, a3, B[b].x, B[b].y);
#pragma unroll
                            for (int l = 0; l < 4; ++l) C[b][m][l] += gl_byte(h[m][l >> 1].sc, s)*D[l];
                        }
                    } else {
#pragma unroll
                        for (int b = 0; b < NP; ++b) gl_mma_i8(C[b][m], a0, a1, a2, a3, B[b].x, B[b].y);
                    }
                }
            }
#pragma unroll
            for (int b = 0; b < NP; ++b) {
                const float4 s = d.s[b][t];
                float (&o)[2][4] = f[k4*4 + b];
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    if constexpr (P8) {     // mins times the sums of the sub-blocks, 64*high + low, then the values
                        int L[4] = {0, 0, 0, 0}, H[4] = {0, 0, 0, 0};
                        const uint2 y = t < 2 ? d.sub[b][g*2 + t] : make_uint2(0, 0);
                        const uint32_t m0 = gl_min4(h[m][0], t), m1 = gl_min4(h[m][1], t);
                        gl_mma_i8(L, m0, m1, 0, 0, (int)y.x, 0);
                        gl_mma_i8(H, m0, m1, 0, 0, (int)y.y, 0);
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const float2 dm = h[m][l >> 1].dm; const float sl = l & 1 ? s.z : s.x;
                            o[m][l] -= sl*dm.y*(float)(64*H[l] + L[l]);
                            o[m][l] += sl*dm.x*(float)C[b][m][l];
                        }
                    } else {
#pragma unroll
                        for (int l = 0; l < 4; ++l)
                            o[m][l] += fmaf(r[m][l >> 1].x*(l & 1 ? s.z : s.x), __int_as_float(C[b][m][l]) - 12582912.0f, -r[m][l >> 1].y*(l & 1 ? s.w : s.y));
                    }
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int col = (cb0 + b)*8 + 2*t + l;
            if (col >= a.ncols) continue;
            float *o = a.s[seg].dst + (int64_t)col*nrows + i0 + g;
            if constexpr (GLU) { o[0] = gl_silu(f[b][1][l])*f[b][0][l]; o[8] = gl_silu(f[b][1][2 + l])*f[b][0][2 + l]; }
            else { o[0] = f[b][0][l]; o[8] = f[b][0][2 + l]; o[16] = f[b][1][l]; o[24] = f[b][1][2 + l]; }
        }
}

// The blocks left after the last full round of the card, each cut in pieces of 128 rows x 32 columns
// (GLU: 64 rows of up and gate).  Everything in registers, no shared memory.
#define GL_PCOLS 32
template <bool GLU, bool P8>
static __global__ void __launch_bounds__(256, 1) gl_read_tail(const gl_read_args a, int first) {
    constexpr int NB = GL_PCOLS/8, RT = GLU ? 8 : 16, REC = P8 ? GL_REC8 : GL_REC;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int nunits = a.y.nunits, nbc = (a.ncols + GL_RCOLS - 1)/GL_RCOLS, NC = GL_RCOLS/GL_PCOLS, id = first + blockIdx.x/(2*NC), piece = blockIdx.x % (2*NC);
    const int cb0 = id % nbc*(GL_RCOLS/8) + piece % NC*NB;
    if (cb0*8 >= a.ncols) return;
    int i0 = (id/nbc*16 + piece/NC*8 + warp)*RT, seg = 0;
    if (!GLU) while (i0 >= a.s[seg].nrows) i0 -= a.s[seg++].nrows;
    const int nrows = a.s[seg].nrows, row0 = GLU ? g + (i0 & 8) : g, row1 = GLU ? row0 : g + 8;
    const char *const p0 = a.s[seg].w + (int64_t)(i0 >> 4)*nunits*REC, *const p1 = GLU ? a.gate + (int64_t)(i0 >> 4)*nunits*REC : p0;
    const int64_t cs = (int64_t)nunits*GL_YW_INTS;
    float f[NB][4] = {};
    gl_wrow n0, n1;
    uint4 nh[2];
    const auto ld = [&](int u) {
        gl_load_row(n0, p0 + (int64_t)u*REC, lane, row0); gl_load_row(n1, p1 + (int64_t)u*REC, lane, row1);
        if (P8) { nh[0] = ((const uint4 *)(p0 + (int64_t)u*REC + GL_REC_HDR))[g]; nh[1] = ((const uint4 *)(p0 + (int64_t)u*REC + GL_REC_HDR))[g + 8]; }
    };
    ld(0);
    for (int u = 0; u < nunits; ++u) {
        const gl_wrow c0 = n0, c1 = n1;
        const uint4 h0 = nh[0], h1 = nh[1];
        if (u + 1 < nunits) ld(u + 1);
        const gl_hdr8 h[2] = {gl_hdr8_of(h0), gl_hdr8_of(h1)};
        const int *const q = a.y.q + cb0*cs + (int64_t)u*GL_YW_INTS + lane*2;
        int C[NB][4] = {};
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            int2 B[NB];
#pragma unroll
            for (int b = 0; b < NB; ++b) B[b] = *(const int2 *)(q + b*cs + s*64);
            const int j = s & ~1, sh = (s & 1)*4;
            const uint32_t a0 = (c0.w[j] >> sh) & 0x0F0F0F0F, a2 = (c0.w[j + 1] >> sh) & 0x0F0F0F0F;
            const uint32_t a1 = (c1.w[j] >> sh) & 0x0F0F0F0F, a3 = (c1.w[j + 1] >> sh) & 0x0F0F0F0F;
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                if constexpr (P8) {
                    int D[4] = {0, 0, 0, 0};
                    gl_mma_i8(D, a0, a1, a2, a3, B[b].x, B[b].y);
#pragma unroll
                    for (int l = 0; l < 4; ++l) C[b][l] += gl_byte(h[l >> 1].sc, s)*D[l];
                } else gl_mma_i8(C[b], a0, a1, a2, a3, B[b].x, B[b].y);
            }
        }
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int64_t c = (int64_t)(cb0 + b)*nunits + u;
            const float4 s = *(const float4 *)(a.y.s + c*8 + 2*t);
            if constexpr (P8) {
                int L[4] = {0, 0, 0, 0}, H[4] = {0, 0, 0, 0};
                const uint2 y = t < 2 ? a.sub[c*16 + g*2 + t] : make_uint2(0, 0);
                const uint32_t m0 = gl_min4(h[0], t), m1 = gl_min4(h[1], t);
                gl_mma_i8(L, m0, m1, 0, 0, (int)y.x, 0);
                gl_mma_i8(H, m0, m1, 0, 0, (int)y.y, 0);
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const float2 dm = h[l >> 1].dm; const float sl = l & 1 ? s.z : s.x;
                    f[b][l] -= sl*dm.y*(float)(64*H[l] + L[l]);
                    f[b][l] += sl*dm.x*(float)C[b][l];
                }
            } else {
                const float2 ab[2] = {c0.ab, c1.ab};
#pragma unroll
                for (int l = 0; l < 4; ++l) f[b][l] += fmaf(ab[l >> 1].x*(l & 1 ? s.z : s.x), (float)C[b][l], -ab[l >> 1].y*(l & 1 ? s.w : s.y));
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int col = (cb0 + b)*8 + 2*t + l;
            if (col >= a.ncols) continue;
            float *o = a.s[seg].dst + (int64_t)col*nrows + i0 + g;
            if constexpr (GLU) o[0] = gl_silu(f[b][2 + l])*f[b][l];
            else { o[0] = f[b][l]; o[8] = f[b][2 + l]; }
        }
}
