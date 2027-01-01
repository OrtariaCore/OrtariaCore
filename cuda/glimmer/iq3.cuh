// IQ3_S weights, 110 bytes per 256 values: packed records and their product with a few rows.
//
// The table of 512 groups of 4 values and the format of the blocks come from the MIT-licensed ggml
// (ggml-common.h, ggml-quants.c).  Copyright (c) 2023-2026 The ggml authors, see licenses/.
#pragma once
#include "mmq.cuh"

// A value is d * (1 + 2*scale) * +-(1, 3, .. 15); the scale is common to 32 values, a group of 4 magnitudes is one
// of 512.  A record holds 16 rows x 256 columns in 1760 bytes, no more than the file, as the MMA lanes read them.
// Lane 4*g + t has the rows g and g+8, and of each sub-block s the values 4t.. and 16+4t..: 16 groups per row.
//   uint4 w[3][32], uint32 z[32]   13 words of a lane: 32 numbers of 13 bits, row g first: group, signs << 9
//   half d[16], uint32 sc[16]      8 scales of 4 bits
#define GL_REC3     1760
#define GL_REC3_D   1664
#define GL_REC3_SC  1696
static const __device__ uint16_t gl_grid3[512] = {        // (value - 1)/2, 4 bits each
    0x0000, 0x0001, 0x0002, 0x0005, 0x0007, 0x0010, 0x0011, 0x0012, 0x0014, 0x0016, 0x0020, 0x0021, 0x0025, 0x0033, 0x0040, 0x0042,
    0x0045, 0x0047, 0x0051, 0x0053, 0x0060, 0x0062, 0x0071, 0x0074, 0x0077, 0x0100, 0x0101, 0x0102, 0x0104, 0x0110, 0x0111, 0x0115,
    0x0120, 0x0123, 0x0127, 0x0131, 0x0135, 0x0144, 0x0161, 0x0165, 0x0172, 0x0200, 0x0201, 0x0205, 0x0207, 0x0210, 0x0213, 0x0216,
    0x0221, 0x0225, 0x0230, 0x0234, 0x0242, 0x0245, 0x0247, 0x0251, 0x0253, 0x0270, 0x0273, 0x0303, 0x0311, 0x0315, 0x0320, 0x0322,
    0x0331, 0x0333, 0x0336, 0x0344, 0x0350, 0x0352, 0x0367, 0x0371, 0x0375, 0x0400, 0x0413, 0x0417, 0x0421, 0x0424, 0x0432, 0x0440,
    0x0443, 0x0451, 0x0470, 0x0502, 0x0504, 0x0520, 0x0522, 0x0526, 0x0533, 0x0541, 0x0545, 0x0547, 0x0566, 0x0573, 0x0606, 0x0611,
    0x0613, 0x0631, 0x0652, 0x0671, 0x0700, 0x0702, 0x0704, 0x0720, 0x0722, 0x0726, 0x0733, 0x0750, 0x0754, 0x1000, 0x1001, 0x1002,
    0x1004, 0x1010, 0x1011, 0x1013, 0x1015, 0x1017, 0x1020, 0x1022, 0x1031, 0x1034, 0x1036, 0x1054, 0x1056, 0x1061, 0x1072, 0x1100,
    0x1101, 0x1103, 0x1106, 0x1110, 0x1114, 0x1121, 0x1130, 0x1133, 0x1141, 0x1150, 0x1152, 0x1170, 0x1176, 0x1200, 0x1212, 0x1215,
    0x1217, 0x1220, 0x1224, 0x1232, 0x1240, 0x1243, 0x1255, 0x1260, 0x1272, 0x1301, 0x1304, 0x1307, 0x1310, 0x1313, 0x1321, 0x1327,
    0x1330, 0x1334, 0x1341, 0x1362, 0x1370, 0x1403, 0x1405, 0x1412, 0x1414, 0x1431, 0x1433, 0x1442, 0x1446, 0x1450, 0x1454, 0x1501,
    0x1510, 0x1513, 0x1521, 0x1530, 0x1532, 0x1551, 0x1620, 0x1624, 0x1627, 0x1644, 0x1646, 0x1701, 0x1703, 0x1710, 0x1712, 0x1721,
    0x1735, 0x1741, 0x1762, 0x1770, 0x2000, 0x2001, 0x2003, 0x2005, 0x2007, 0x2010, 0x2012, 0x2014, 0x2016, 0x2021, 0x2023, 0x2027,
    0x2030, 0x2032, 0x2041, 0x2043, 0x2045, 0x2050, 0x2052, 0x2067, 0x2070, 0x2073, 0x2075, 0x2100, 0x2102, 0x2110, 0x2113, 0x2117,
    0x2122, 0x2125, 0x2131, 0x2134, 0x2142, 0x2151, 0x2201, 0x2204, 0x2207, 0x2221, 0x2223, 0x2230, 0x2237, 0x2241, 0x2253, 0x2257,
    0x2271, 0x2274, 0x2300, 0x2302, 0x2305, 0x2311, 0x2322, 0x2324, 0x2331, 0x2333, 0x2342, 0x2350, 0x2366, 0x2401, 0x2407, 0x2420,
    0x2423, 0x2432, 0x2435, 0x2441, 0x2472, 0x2475, 0x2504, 0x2511, 0x2522, 0x2537, 0x2540, 0x2553, 0x2570, 0x2600, 0x2602, 0x2607,
    0x2621, 0x2655, 0x2661, 0x2705, 0x2711, 0x2726, 0x2730, 0x2743, 0x2750, 0x3002, 0x3011, 0x3013, 0x3015, 0x3017, 0x3022, 0x3031,
    0x3033, 0x3035, 0x3042, 0x3044, 0x3047, 0x3051, 0x3063, 0x3071, 0x3101, 0x3103, 0x3105, 0x3114, 0x3121, 0x3123, 0x3140, 0x3160,
    0x3172, 0x3176, 0x3200, 0x3212, 0x3220, 0x3232, 0x3234, 0x3250, 0x3301, 0x3310, 0x3314, 0x3321, 0x3323, 0x3327, 0x3330, 0x3341,
    0x3343, 0x3347, 0x3355, 0x3373, 0x3403, 0x3411, 0x3416, 0x3422, 0x3431, 0x3452, 0x3460, 0x3464, 0x3501, 0x3510, 0x3512, 0x3525,
    0x3532, 0x3544, 0x3556, 0x3573, 0x3616, 0x3641, 0x3701, 0x3703, 0x3720, 0x3722, 0x3735, 0x4000, 0x4004, 0x4012, 0x4020, 0x4024,
    0x4027, 0x4032, 0x4041, 0x4050, 0x4070, 0x4102, 0x4107, 0x4111, 0x4113, 0x4122, 0x4130, 0x4135, 0x4143, 0x4151, 0x4155, 0x4201,
    0x4203, 0x4210, 0x4215, 0x4221, 0x4233, 0x4240, 0x4257, 0x4262, 0x4270, 0x4304, 0x4311, 0x4313, 0x4320, 0x4322, 0x4331, 0x4335,
    0x4400, 0x4402, 0x4424, 0x4437, 0x4440, 0x4471, 0x4505, 0x4507, 0x4521, 0x4562, 0x4613, 0x4634, 0x4660, 0x4710, 0x4715, 0x4730,
    0x4743, 0x4751, 0x5002, 0x5010, 0x5014, 0x5022, 0x5040, 0x5044, 0x5047, 0x5052, 0x5066, 0x5074, 0x5101, 0x5103, 0x5105, 0x5112,
    0x5121, 0x5132, 0x5172, 0x5200, 0x5211, 0x5223, 0x5230, 0x5236, 0x5253, 0x5302, 0x5307, 0x5310, 0x5327, 0x5344, 0x5351, 0x5365,
    0x5373, 0x5401, 0x5404, 0x5420, 0x5432, 0x5446, 0x5512, 0x5526, 0x5551, 0x5553, 0x5642, 0x5702, 0x5704, 0x5722, 0x6011, 0x6013,
    0x6015, 0x6031, 0x6033, 0x6060, 0x6100, 0x6120, 0x6127, 0x6164, 0x6212, 0x6234, 0x6242, 0x6255, 0x6262, 0x6270, 0x6300, 0x6314,
    0x6321, 0x6340, 0x6425, 0x6443, 0x6462, 0x6500, 0x6503, 0x6534, 0x6560, 0x6605, 0x6640, 0x6711, 0x6713, 0x7000, 0x7004, 0x7007,
    0x7020, 0x7022, 0x7036, 0x7040, 0x7054, 0x7062, 0x7102, 0x7111, 0x7124, 0x7143, 0x7145, 0x7201, 0x7204, 0x7210, 0x7216, 0x7221,
    0x7230, 0x7251, 0x7302, 0x7332, 0x7335, 0x7353, 0x7401, 0x7405, 0x7413, 0x7420, 0x7450, 0x7522, 0x7542, 0x7602, 0x7631, 0x7700,
};
// Decoding tables in shared memory.  Big: the 4 signed bytes of the 8192 numbers, 32 KB, one block on an SM.
// Small: the 512 groups, then a mask for the 16 cases of signs: 7 instructions a group instead of 3.
#define GL_LUT3_BIG   8192
#define GL_LUT3_SMALL 528
static __device__ __forceinline__ uint32_t gl_neg3(uint32_t s) { return ((s*0x00204081u) & 0x01010101u)*0xFEu; }    // an odd v: -v is v with all bits but the lowest flipped
template <bool BIG> static __device__ __forceinline__ void gl_lut3(uint32_t *lut, int nt) {
    for (int i = threadIdx.x; i < 512; i += nt) {
        const uint32_t v = gl_grid3[i], a = (v | v << 8) & 0x00FF00FFu, b = 2*((a | a << 4) & 0x0F0F0F0Fu) + 0x01010101u;
        if (!BIG) lut[i] = b;
        else for (int s = 0; s < 16; ++s) lut[i | s << 9] = b ^ gl_neg3(s);
    }
    if (!BIG && threadIdx.x < 16) lut[512 + threadIdx.x] = gl_neg3(threadIdx.x);
}

// IQ3_S blocks -> records.  Block: one tile, 8 warps of units.
static __global__ void gl_pack3(const uint8_t *__restrict__ x, char *__restrict__ rec, int nunits) {
    const int tile = blockIdx.x, l = threadIdx.x & 31, g = l >> 2, t = l & 3;
    for (int u = threadIdx.x >> 5; u < nunits; u += blockDim.x >> 5) {
        uint32_t w[13] = {};
        char *o = rec + ((int64_t)tile*nunits + u)*GL_REC3;
        for (int r = 0; r < 2; ++r) {
            const uint8_t *b = x + ((int64_t)(tile*16 + g + 8*r)*nunits + u)*110, *qs = b + 2, *qh = b + 66, *sg = b + 74, *sc = b + 106;
            for (int n = 0; n < 16; ++n) {
                const int s = n >> 1, k = 4*(n & 1) + t, at = 13*(16*r + n);     // group k of 8 of the sub-block
                const uint32_t v = qs[8*s + k] | (uint32_t)((qh[s] >> k) & 1) << 8 | ((uint32_t)(sg[4*s + (k >> 1)] >> (4*(k & 1))) & 15) << 9;
                w[at >> 5] |= v << (at & 31);
                if ((at & 31) > 19) w[(at >> 5) + 1] |= v >> (32 - (at & 31));
            }
            if (t == r) {
                ((uint16_t *)(o + GL_REC3_D))[g + 8*r] = b[0] | b[1] << 8;
                ((uint32_t *)(o + GL_REC3_SC))[g + 8*r] = sc[0] | sc[1] << 8 | sc[2] << 16 | (uint32_t)sc[3] << 24;
            }
        }
        for (int j = 0; j < 3; ++j) ((uint4 *)o)[j*32 + l] = make_uint4(w[4*j], w[4*j + 1], w[4*j + 2], w[4*j + 3]);
        ((uint32_t *)(o + 1536))[l] = w[12];
    }
}

// The words of a lane, then 4 values of group i (0..15 row g, 16..31 row g+8); i is a constant once unrolled.
struct gl_w3 { uint32_t w[13]; };
static __device__ __forceinline__ gl_w3 gl_ld3(const char *rec, int lane) {
    gl_w3 r;
#pragma unroll
    for (int j = 0; j < 3; ++j) { const uint4 v = ((const uint4 *)rec)[j*32 + lane]; r.w[4*j] = v.x; r.w[4*j + 1] = v.y; r.w[4*j + 2] = v.z; r.w[4*j + 3] = v.w; }
    r.w[12] = ((const uint32_t *)(rec + 1536))[lane];
    return r;
}
template <bool BIG> static __device__ __forceinline__ uint32_t gl_val3(const gl_w3 &x, int i, const uint32_t *lut) {
    const int at = 13*i - 2, j = at >> 5, r = at & 31;                      // the number times 4: an address
    const uint32_t k = i == 0 ? x.w[0] << 2 : r <= 17 ? x.w[j] >> r : __funnelshift_rc(x.w[j], x.w[j + 1], r);
    const auto at4 = [&](uint32_t o) { return *(const uint32_t *)((const char *)lut + o); };
    if (BIG) return at4(k & 0x7FFC);
    return at4(k & 0x7FC) ^ at4(2048 + ((k >> 9) & 0x3C));
}
// d*(1 + 2*n), n the scale of sub-block s, exact: 1 + n/16 read as a float, times 32d, minus 31d.
static __device__ __forceinline__ float gl_scale3(float d32, float d31, uint32_t sc, int s) {
    const uint32_t n = s < 5 ? sc << (19 - 4*s) : sc >> (4*s - 19);
    return fmaf(d32, __uint_as_float((n & 0x780000u) | 0x3F800000u), -d31);
}
// Products from 1.5*2^23: the sum, below 2^17, reads as the float 12582912 + sum.  Then d*sum = fma(d, that, -d*12582912),
// rounded once, since d has 11 bits: no conversion and one operation less.
#define GL_MBASE  0x4B400000
#define GL_MBASEF 12582912.0f
#ifndef GL_AMD
static __device__ __forceinline__ void gl_mma_i8_base(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int b0, int b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(GL_MBASE));
}
#else                       // Radeon: rocm/glimmer
static __device__ __forceinline__ void gl_mma_i8_base(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int b0, int b1) {
    c[0] = c[1] = c[2] = c[3] = GL_MBASE; gla_tensor_i8(c, a0, a1, a2, a3, b0, b1);
}
#endif

// Activations of a unit (layout.cuh) in the registers of a lane.
// used: sub-block k is done, its registers take the ones of the next unit, whose latency is hidden that way.
template <int NC> struct gl_yreg {
    int4 q[NC][4]; uint4 s[NC][2]; const int4 *next;
    __device__ __forceinline__ void used(int k, int lane) {
        if (k & 1)
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                q[c][k >> 1] = next[c*GL_Y_INT4 + (k >> 1)*32 + lane];
                if ((k & 3) == 3) s[c][k >> 2] = ((const uint4 *)(next + c*GL_Y_INT4 + 128))[2*(lane & 3) + (k >> 2)];
            }
    }
    __device__ __forceinline__ void load(const int4 *y, int lane) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int j = 0; j < 4; ++j) q[c][j] = y[c*GL_Y_INT4 + j*32 + lane];
#pragma unroll
            for (int j = 0; j < 2; ++j) s[c][j] = ((const uint4 *)(y + c*GL_Y_INT4 + 128))[2*(lane & 3) + j];
        }
    }
    __device__ __forceinline__ int2 val(int c, int k) const { const int4 v = q[c][k >> 1]; return k & 1 ? make_int2(v.z, v.w) : make_int2(v.x, v.y); }
};
// sum += records * activations, for M records over the same unit
template <bool BIG, int NC, int M>
static __device__ __forceinline__ void gl_mul3(float (&sum)[M][NC][4], const char *rec, gl_yreg<NC> &y, const uint32_t *lut, int lane) {
    const int g = lane >> 2;
    gl_w3 x[M]; float d32[M][2], d31[M][2]; uint32_t sc[M][2];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const char *r = rec + m*GL_REC3;
        x[m] = gl_ld3(r, lane);
#pragma unroll
        for (int i = 0; i < 2; ++i) { const float d = __half2float(((const half *)(r + GL_REC3_D))[g + 8*i])*(1.0f/GL_DUP); d32[m][i] = d*32.0f; d31[m][i] = d*31.0f; sc[m][i] = ((const uint32_t *)(r + GL_REC3_SC))[g + 8*i]; }
    }
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int2 q[NC]; float2 dy[NC], db[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const uint4 sq = y.s[c][s >> 2];
            const uint32_t sw = (s & 2) ? ((s & 1) ? sq.w : sq.z) : ((s & 1) ? sq.y : sq.x);
            q[c] = y.val(c, s); dy[c] = __half22float2(*(const half2 *)&sw);
            db[c] = make_float2(dy[c].x*GL_MBASEF, dy[c].y*GL_MBASEF);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint32_t a0 = gl_val3<BIG>(x[m], 2*s, lut), a1 = gl_val3<BIG>(x[m], 16 + 2*s, lut), a2 = gl_val3<BIG>(x[m], 2*s + 1, lut), a3 = gl_val3<BIG>(x[m], 17 + 2*s, lut);
            const float s0 = gl_scale3(d32[m][0], d31[m][0], sc[m][0], s), s1 = gl_scale3(d32[m][1], d31[m][1], sc[m][1], s);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int C[4];
                gl_mma_i8_base(C, a0, a1, a2, a3, q[c].x, q[c].y);
#pragma unroll
                for (int l = 0; l < 4; ++l)
                    sum[m][c][l] = fmaf(l & 2 ? s1 : s0, fmaf(l & 1 ? dy[c].y : dy[c].x, __int_as_float(C[l]), l & 1 ? -db[c].y : -db[c].x), sum[m][c][l]);
            }
        }
        y.used(s, lane);
    }
}

static __device__ __forceinline__ void gl_cp_rec3(uint32_t dst, const char *src, int lane) {
#pragma unroll
    for (int i = 0; i < GL_REC3/16; i += 32) if (i + lane < GL_REC3/16) gl_cp16(dst + 16*(i + lane), src + 16*(i + lane));
}

// Any set of matrices with the same input, IQ3_S and plain Q4_K, in one launch: gl_few and gl_few8, two tiles a block.
struct gl_mixed { gl_seg s[4]; bool iq3[4]; int nseg; const int4 *y; const float *sub; int nunits; };
template <int NC> union gl_mixed_mem {
    gl_few8_mem<NC> q4;
    struct { uint32_t lut[GL_LUT3_SMALL]; char w[2][2][2][GL_REC3]; } i3;
};
template <int NC = GL_TCG>
static __global__ void __launch_bounds__(64, 4) gl_few_mixed(const gl_mixed a) {
    __shared__ __align__(16) char smem[sizeof(gl_mixed_mem<NC>)];
    gl_mixed_mem<NC> &M = *(gl_mixed_mem<NC> *)smem;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, nunits = a.nunits;
    int tile = blockIdx.x*2, sg = 0;
    while (sg < a.nseg - 1 && tile >= a.s[sg].ntiles) tile -= a.s[sg++].ntiles;
    const char *const w = a.s[sg].w;
    if (!a.iq3[sg]) {
        const gl_few8_args b = {w, a.s[sg].dst, a.y, a.sub, a.s[sg].ntiles*16, nunits};
        gl_few8_run<NC>(b, tile, M.q4);
        return;
    }
    const auto load = [&](int stage, int u) {
#pragma unroll
        for (int m = 0; m < 2; ++m) gl_cp_rec3((uint32_t)__cvta_generic_to_shared(M.i3.w[warp][stage][m]), w + ((int64_t)(tile + m)*nunits + u)*GL_REC3, lane);
    };
    float sum[2][NC][4] = {};
    gl_yreg<NC> y;
    load(0, warp); gl_cp_commit();
    gl_lut3<false>(M.i3.lut, 64);
    y.load(a.y + warp*GL_CG*GL_Y_INT4, lane);
    __syncthreads();
    for (int it = 0, u = warp; u < nunits; ++it, u += 2) {      // a warp takes every second unit
        if (u + 2 < nunits) load((it + 1) & 1, u + 2);
        gl_cp_commit();
        gl_cp_wait<1>();
        GL_WARP_SYNC();
        y.next = a.y + (u + 2 < nunits ? u + 2 : u)*GL_CG*GL_Y_INT4;
        gl_mul3<false>(sum, M.i3.w[warp][it & 1][0], y, M.i3.lut, lane);
        GL_WARP_SYNC();
    }
    __syncthreads();
    constexpr int NSUM = 2*NC*4;
    float *const fl = &sum[0][0][0], *const buf = (float *)M.i3.w;
    static_assert(NSUM*128 <= (int)sizeof(M.i3.w), "sums");
    if (warp) {
#pragma unroll
        for (int i = 0; i < NSUM; ++i) buf[i*32 + lane] = fl[i];
    }
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int i = 0; i < NSUM; ++i) fl[i] += buf[i*32 + lane];
    const int64_t nrows = (int64_t)a.s[sg].ntiles*16;
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int l = 0; l < 4; ++l)
#pragma unroll
            for (int m = 0; m < 2; ++m) a.s[sg].dst[(c*8 + 2*t + (l & 1))*nrows + (tile + m)*16 + g + 8*(l >> 1)] = sum[m][c][l];
}

// The two big products of a layer: 8 warps a block, a block on an SM.  A warp has two tiles over 26 units.  GLU: up and gate, silu(gate)*up quantised for the down matrix (gl_glu).  Down: 78
// units, in 3 parts that the next kernel adds, dst[part][col][row]: 156 and 78 blocks, for 82 SMs.
#define GL_FFN3_NU 26
struct gl_ffn3_mem { uint32_t lut[GL_LUT3_BIG]; char w[2][8][2][GL_REC3]; };
template <bool GLU, int NC = GL_TCG>
static __global__ void __launch_bounds__(256, 1) gl_ffn3(const gl_mats a) {
    extern __shared__ __align__(16) char smem[];
    gl_ffn3_mem &M = *(gl_ffn3_mem *)smem;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, nt = a.s[0].ntiles;
    const int id = blockIdx.x*8 + warp, part = GLU ? 0 : id/(nt/2), tile = GLU ? id : id % (nt/2)*2, first = part*GL_FFN3_NU;
    const char *const w0 = a.s[0].w + ((int64_t)tile*a.nunits + first)*GL_REC3, *const w1 = GLU ? a.gate + ((int64_t)tile*a.nunits + first)*GL_REC3 : w0 + (int64_t)a.nunits*GL_REC3;
    const auto load = [&](int u) {
        gl_cp_rec3((uint32_t)__cvta_generic_to_shared(M.w[u & 1][warp][0]), w0 + (int64_t)u*GL_REC3, lane);
        gl_cp_rec3((uint32_t)__cvta_generic_to_shared(M.w[u & 1][warp][1]), w1 + (int64_t)u*GL_REC3, lane);
    };
    float sum[2][NC][4] = {};
    load(0); gl_cp_commit();
    gl_lut3<true>(M.lut, 256);
    gl_yreg<NC> y;
    y.load(a.y + first*GL_CG*GL_Y_INT4, lane);
    __syncthreads();
    for (int u = 0; u < GL_FFN3_NU; ++u) {
        if (u + 1 < GL_FFN3_NU) load(u + 1);
        gl_cp_commit();
        gl_cp_wait<1>();
        GL_WARP_SYNC();
        y.next = a.y + (first + min(u + 1, GL_FFN3_NU - 1))*GL_CG*GL_Y_INT4;
        gl_mul3<true>(sum, M.w[u & 1][warp][0], y, M.lut, lane);
        GL_WARP_SYNC();
    }
    __syncthreads();
    if constexpr (GLU) gl_glu_out<NC>(a, sum, M.lut, 4);
    else {
        const int64_t nrows = (int64_t)nt*16;
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int l = 0; l < 4; ++l)
#pragma unroll
                for (int m = 0; m < 2; ++m) a.s[0].dst[((int64_t)part*GL_ROWS + c*8 + 2*t + (l & 1))*nrows + (tile + m)*16 + g + 8*(l >> 1)] = sum[m][c][l];
    }
}
