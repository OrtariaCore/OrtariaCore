// Muse Glimmer engine: wide batches (reading) with IQ3_S weights, the shapes of read.cuh.
// The scales of the sub-blocks are odd integers up to 31 and an activation unit has one scale, so a unit is added in
// integers: |sum| <= 8*31*32*15*127 < 2^24, exact as a float.
#pragma once
#include "read.cuh"
#include "iq3.cuh"

#define GL_R3COLS 256           // columns of a block
struct gl_read3_mem {
    static constexpr int NS = 3;
    uint32_t lut[GL_LUT3_BIG];
    struct { int2 q[8][8][32]; float4 s[8][4]; } st[NS];          // activations: 64 columns of a unit
    char w[8][GL_REC3];
};

// A unit of M records in the registers of a lane.
template <int M> struct gl_unit3 {
    gl_w3 x[M]; uint32_t sc[M][2]; float d[M][2];
    __device__ __forceinline__ void load(int m, const char *rec, int lane) {
        x[m] = gl_ld3(rec, lane);
#pragma unroll
        for (int i = 0; i < 2; ++i) { const int r = (lane >> 2) + 8*i; d[m][i] = __half2float(((const half *)(rec + GL_REC3_D))[r]); sc[m][i] = ((const uint32_t *)(rec + GL_REC3_SC))[r]; }
    }
};
// Rows g and g+8, the 8 values of sub-block s that a lane multiplies: the order of gl_mma_i8.
template <bool BIG> static __device__ __forceinline__ uint4 gl_dec3(const gl_w3 &x, int s, const uint32_t *lut) {
    return make_uint4(gl_val3<BIG>(x, 2*s, lut), gl_val3<BIG>(x, 16 + 2*s, lut), gl_val3<BIG>(x, 2*s + 1, lut), gl_val3<BIG>(x, 17 + 2*s, lut));
}
static __device__ __forceinline__ int gl_odd3(uint32_t sc, int s) { return (int)(((s ? sc >> (4*s - 1) : sc << 1) & 0x1E) | 1); }
// f += records * activations, for NP groups of 8 columns.  a(m, s): the decoded weights, q(b, s): the activations,
// s4(b): {d, sum} of the lane's two columns.
template <int M, int NP, typename A, typename Q, typename S>
static __device__ __forceinline__ void gl_mul_unit3(float (*f)[M][4], const uint32_t (&sc)[M][2], const float (&wd)[M][2], const A &a, const Q &q, const S &s4) {
    int C[NP][M][4];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int2 B[NP];
#pragma unroll
        for (int b = 0; b < NP; ++b) B[b] = q(b, s);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 v = a(m, s);
            const int k0 = gl_odd3(sc[m][0], s), k1 = gl_odd3(sc[m][1], s);
#pragma unroll
            for (int b = 0; b < NP; ++b) {
                int D[4] = {0, 0, 0, 0};
                gl_mma_i8(D, v.x, v.y, v.z, v.w, B[b].x, B[b].y);
#pragma unroll
                for (int l = 0; l < 4; ++l) C[b][m][l] = (l & 2 ? k1 : k0)*D[l] + (s ? C[b][m][l] : 0);
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NP; ++b) {
        const float4 y = s4(b);
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int l = 0; l < 4; ++l) f[b][m][l] = fmaf(wd[m][l >> 1]*(l & 1 ? y.z : y.x), (float)C[b][m][l], f[b][m][l]);
    }
}

// A block computes 128 rows x 256 columns (GLU: 64 rows of up, 4 warps, and of gate), a warp 16 rows.  Decoding is
// what this format adds: a warp decodes a group for 64 columns, against 32 in gl_read.
template <bool GLU>
static __global__ void __launch_bounds__(256, 1) gl_read3(const gl_read_args a) {
    typedef gl_read3_mem mem;
    constexpr int NB = GL_R3COLS/8, NQ = NB/8, NP = 8, NS = mem::NS;
    extern __shared__ __align__(16) char smem[];
    mem &M = *(mem *)smem;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int nunits = a.y.nunits, steps = nunits*NQ, ngroups = (a.ncols + 7)/8, nbc = (a.ncols + GL_R3COLS - 1)/GL_R3COLS;
    const int cb0 = blockIdx.x % nbc*NB;
    int i0 = (GLU ? blockIdx.x/nbc*4 + (warp & 3) : blockIdx.x/nbc*8 + warp)*16, seg = 0;
    if (!GLU) while (i0 >= a.s[seg].nrows) i0 -= a.s[seg++].nrows;
    const int nrows = a.s[seg].nrows;
    const char *const p0 = (GLU && warp > 3 ? a.gate : a.s[seg].w) + (int64_t)(i0 >> 4)*nunits*GL_REC3;
    const auto adr = [](const void *p) { return (uint32_t)__cvta_generic_to_shared(p); };
    const auto load_w = [&](int u) { gl_cp_rec3(adr(M.w[warp]), p0 + (int64_t)u*GL_REC3, lane); };
    const auto load_q = [&](int k) {        // 8 groups of 2 KB, one a warp
        auto &d = M.st[k % NS];
        const int u = k/NQ, cb = cb0 + k % NQ*8 + warp;
        if (cb >= ngroups) return;
        const int64_t c = (int64_t)cb*nunits + u;
        const uint4 *const q = (const uint4 *)(a.y.q + c*GL_YW_INTS);
#pragma unroll
        for (int i = 0; i < 4; ++i) { const int o = i*32 + lane; gl_cp16(adr((uint4 *)d.q[warp] + o), q + o); }
        if (lane < 4) gl_cp16(adr(&d.s[warp][lane]), a.y.s + c*8 + 2*lane);
    };
    float f[NB][1][4] = {};
    load_w(0);
#pragma unroll
    for (int k = 0; k < NS - 1; ++k) { load_q(k); gl_cp_commit(); }
    gl_lut3<true>(M.lut, 256);
#pragma unroll 1
    for (int u = 0; u < nunits; ++u) {
        gl_unit3<1> w;
#pragma unroll
        for (int k4 = 0; k4 < NQ; ++k4) {
            const int k = u*NQ + k4;
            gl_cp_wait<NS - 2>();
            __syncthreads();
            if (k4 == 0) {
                w.load(0, M.w[warp], lane);
                GL_WARP_SYNC();
                if (u + 1 < nunits) load_w(u + 1);
            }
            if (k + NS - 1 < steps) load_q(k + NS - 1);
            gl_cp_commit();
            if (cb0 + k4*8 >= ngroups) continue;
            const auto &d = M.st[k % NS];
            gl_mul_unit3<1, NP>(f + k4*8, w.sc, w.d, [&](int m, int s) { return gl_dec3<true>(w.x[m], s, M.lut); },
                                [&](int b, int s) { return d.q[b][s][lane]; }, [&](int b) { return d.s[b][t]; });
        }
    }
    float *const z = (float *)smem;         // the gate, [warp][group of columns][value][lane]
    if constexpr (GLU) {
        __syncthreads();
        if (warp > 3)
#pragma unroll
            for (int i = 0; i < NB*4; ++i) z[((warp & 3)*NB*4 + i)*32 + lane] = f[i >> 2][0][i & 3];
        __syncthreads();
        if (warp > 3) return;
    }
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int col = (cb0 + b)*8 + 2*t + l;
            if (col >= a.ncols) continue;
            float *o = a.s[seg].dst + (int64_t)col*nrows + i0 + g;
            if constexpr (GLU) { const float *y = z + ((warp*NB + b)*4 + l)*32 + lane; o[0] = gl_silu(y[0])*f[b][0][l]; o[8] = gl_silu(y[64])*f[b][0][2 + l]; }
            else { o[0] = f[b][0][l]; o[8] = f[b][0][2 + l]; }
        }
}

// The blocks left after the last full round of the card (see gl_read_tail), in pieces of 128 rows x 32 columns, 8 a
// block; for up and gate two blocks, 128 rows.  Dynamic shared memory: the table.
template <bool GLU>
static __global__ void __launch_bounds__(256, 1) gl_read_tail3(const gl_read_args a, int first) {
    constexpr int NB = GL_PCOLS/8, NC = GL_R3COLS/GL_PCOLS, NM = GLU ? 2 : 1;
    extern __shared__ __align__(16) uint32_t lut[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int nunits = a.y.nunits, nbc = (a.ncols + GL_R3COLS - 1)/GL_R3COLS, id = first + blockIdx.x/NC;
    const int cb0 = id % nbc*(GL_R3COLS/8) + blockIdx.x % NC*NB;
    if (cb0*8 >= a.ncols) return;
    int i0 = (id/nbc*8 + warp)*16, seg = 0;
    if (!GLU) while (i0 >= a.s[seg].nrows) i0 -= a.s[seg++].nrows;
    const int nrows = a.s[seg].nrows;
    const char *const p0 = a.s[seg].w + (int64_t)(i0 >> 4)*nunits*GL_REC3, *const p1 = GLU ? a.gate + (int64_t)(i0 >> 4)*nunits*GL_REC3 : nullptr;
    const int64_t cs = (int64_t)nunits*GL_YW_INTS;
    float f[NB][NM][4] = {};
    gl_unit3<NM> next;
    const auto ld = [&](int u) { next.load(0, p0 + (int64_t)u*GL_REC3, lane); if constexpr (GLU) next.load(1, p1 + (int64_t)u*GL_REC3, lane); };
    ld(0);
    gl_lut3<true>(lut, 256);
    __syncthreads();
#pragma unroll 1
    for (int u = 0; u < nunits; ++u) {
        const gl_unit3<NM> w = next;
        if (u + 1 < nunits) ld(u + 1);
        const int *const q = a.y.q + cb0*cs + (int64_t)u*GL_YW_INTS + lane*2;
        gl_mul_unit3<NM, NB>(f, w.sc, w.d, [&](int m, int s) { return gl_dec3<true>(w.x[m], s, lut); }, [&](int b, int s) { return *(const int2 *)(q + b*cs + s*64); },
                             [&](int b) { return *(const float4 *)(a.y.s + ((int64_t)(cb0 + b)*nunits + u)*8 + 2*t); });
    }
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int col = (cb0 + b)*8 + 2*t + l;
            if (col >= a.ncols) continue;
            float *o = a.s[seg].dst + (int64_t)col*nrows + i0 + g;
            if constexpr (GLU) { o[0] = gl_silu(f[b][1][l])*f[b][0][l]; o[8] = gl_silu(f[b][1][2 + l])*f[b][0][2 + l]; }
            else { o[0] = f[b][0][l]; o[8] = f[b][0][2 + l]; }
        }
}
