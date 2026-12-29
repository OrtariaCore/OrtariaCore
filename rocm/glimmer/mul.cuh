// The matrix products of Glimmer on a Radeon: one kernel for a few rows (decoding) and for a wide batch (reading), for every weight format.
//
// A wave multiplies M tiles of 16 rows by 8*CG columns, unit after unit of 256 values, straight from the memory of the card: the
// waves of a block walk along the same units, so what one brings into the cache of the processor serves the others, with no barrier
// before the end.  shares: waves that split the units of a tile, their sums are added at the end, always in the same order.
// Blocks of 64 to 256 lanes: the number of waves, of shares and of column ranges in a block are arguments (gla_shape).
//
// Order D, dot4: a lane has a quarter of the values of two rows and multiplies them by all the columns; the quarters are added at the
// end.  Order W, WMMA: a lane has a row; the products of its row with 8 columns come out in it, so scales and sums stay there.
#pragma once
#include "heads.cuh"
#include "weights.cuh"

#define GLA_MAXWAVES 8
#define GLA_SEGS 10

struct gla_seg { const char *w; float *dst; int ntiles, type; };
struct gla_args {
    gla_seg s[GLA_SEGS]; int nseg;
    int glu;                                // s[0] is up, s[1] the gate: silu(gate)*up -> s[0].dst
    const int4 *few; const float *subf;     // a few rows: activations and sums of the sub-blocks (gl_quant_few)
    gl_ywide wide; const uint32_t *subw;    // a batch (gl_quant_wide)
    int nunits, ncols, shares, across;      // across: ranges of 8*CG columns side by side in a block
};
struct gla_where { int cb, u0, step, lane; };       // first group of 8 columns, units, lane

// sum += the products of a type.  A few rows: each sub-block has the scale of its activations.  Products below 2^22 are added to
// 1.5*2^23 and read as floats, as in iq3.cuh.
//
// A step is a sub-block of 32 values by 8 columns, 16 in order W.  Activations are asked for 1 or 3 steps ahead, weights a sub-block ahead,
// and GL_ORDER keeps the compiler from asking for a whole unit at once: the registers of a wave would not hold it.
template <int TY, bool WIDE, int M, int CG>
static __device__ __forceinline__ void gla_run_d(float (&sum)[M][2][CG*8], const uint8_t *w, int64_t row, const gla_args &a, const gla_where &at, const uint32_t *lut) {
    typedef gla_t<TY> T;
    constexpr int N = CG*8, E = 8*CG, R = WIDE && T::PAIR ? 2 : 4;     // R: steps in registers
    constexpr bool SUBS = T::MINS && !T::ONE, TAIL = WIDE || T::MINS;
    const int lane = at.lane, t = lane & 3, nunits = a.nunits, all = (a.ncols + 7)/8;
    if (at.u0 >= nunits) return;
    gla_dreg<TY> x[M], next[M];
    struct { uint2 q[8]; uint32_t d[4]; } y[R];
    struct { float2 v[8]; uint32_t p[8]; } z[2];
    uint32_t ww[2][M][2][2];
    int cg[CG];                                 // groups of 8 columns
#pragma unroll
    for (int c = 0; c < CG; ++c) cg[c] = WIDE ? min(at.cb + c, all - 1) : c;
    const auto ask_y = [&](int u, int e) {
        const int s = e/CG, c = e % CG;
        const uint2 *const p = WIDE ? (const uint2 *)a.wide.q + ((int64_t)cg[c]*nunits + u)*(GL_YW_INTS/2) + s*32 + t
                                    : (const uint2 *)(a.few + u*(GL_CG*GL_Y_INT4) + c*GL_Y_INT4 + (s >> 1)*32 + t) + (s & 1);
#pragma unroll
        for (int n = 0; n < 8; ++n) y[e % R].q[n] = p[(WIDE ? 4 : 8)*n];
        if (!WIDE)
#pragma unroll
            for (int n = 0; n < 4; ++n) y[e % R].d[n] = ((const uint32_t *)(a.few + u*(GL_CG*GL_Y_INT4) + c*GL_Y_INT4 + 128))[n*8 + s];
    };
    const auto ask_w = [&](const gla_dreg<TY> (&r)[M], int s) {
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int i = 0; i < 2; ++i) { ww[s & 1][m][i][0] = r[m].word(i, s, 0, t, lut); ww[s & 1][m][i][1] = r[m].word(i, s, 1, t, lut); }
    };
    const auto ask_z = [&](int u, int c) {      // the scale of the unit, and what the mins multiply
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int64_t col = ((int64_t)cg[c]*nunits + u)*8 + n;
            if (WIDE) z[c & 1].v[n] = a.wide.s[col];
            else if (T::ONE) z[c & 1].v[n].y = ((const float *)(a.few + u*(GL_CG*GL_Y_INT4) + c*GL_Y_INT4 + 136))[n];
            else if (SUBS) z[c & 1].v[n] = ((const float2 *)(a.subf + (int64_t)((u*GL_CG + c)*8 + n)*8))[t];
            if (WIDE && SUBS) z[c & 1].p[n] = a.subw[col*4 + t];
        }
    };
#pragma unroll
    for (int m = 0; m < M; ++m) next[m].load(w + m*row + (int64_t)at.u0*T::REC, lane);
    ask_w(next, 0);
#pragma unroll
    for (int e = 0; e < R - 1; ++e) ask_y(at.u0, e);
#pragma unroll 1
    for (int u = at.u0; u < nunits; u += at.step) {
        const int un = min(u + at.step, nunits - 1);                // the last unit reads one for nothing: no branch
        GL_ORDER();
#pragma unroll
        for (int m = 0; m < M; ++m) { x[m] = next[m]; next[m].load(w + m*row + (int64_t)un*T::REC, lane); }
        int C[M][2][N];
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const int s = e/CG, c = e % CG;
            GL_ORDER();
            if (e + R - 1 < E) ask_y(u, e + R - 1); else ask_y(un, e + R - 1 - E);
            if (!c) { if (s < 7) ask_w(x, s + 1); else ask_w(next, 0); }
            if (TAIL && e == E - 2) ask_z(u, 0);
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint32_t w0 = ww[s & 1][m][i][0], w1 = ww[s & 1][m][i][1];
                    const int k0 = x[m].h[i].scale(s, 0), k1 = T::HALF ? x[m].h[i].scale(s, 1) : k0;
                    const float f = x[m].h[i].ab().x*(1.0f/GL_DUP), f0 = f*(float)k0, f1 = f*(float)k1;
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        const uint2 q = y[e % R].q[n];
                        if constexpr (WIDE) {
                            const int b = s ? C[m][i][8*c + n] : 0;
                            if constexpr (T::ONE) C[m][i][8*c + n] = gla_dot4(w1, q.y, gla_dot4(w0, q.x, b));
                            else if constexpr (T::HALF) C[m][i][8*c + n] = b + k0*gla_dot4(w0, q.x, 0) + k1*gla_dot4(w1, q.y, 0);
                            else C[m][i][8*c + n] = b + k0*gla_dot4(w1, q.y, gla_dot4(w0, q.x, 0));
                            GL_NOW(C[m][i][8*c + n]);
                        } else {
                            const float2 d = __half22float2(*(const half2 *)&y[e % R].d[n >> 1]);
                            const float dy = n & 1 ? d.y : d.x;
                            float &o = sum[m][i][8*c + n];
                            if constexpr (T::HALF) {
                                o = fmaf(f0*dy, __int_as_float(gla_dot4(w0, q.x, GL_MBASE)) - GL_MBASEF, o);
                                o = fmaf(f1*dy, __int_as_float(gla_dot4(w1, q.y, GL_MBASE)) - GL_MBASEF, o);
                            } else o = fmaf(f0*dy, __int_as_float(gla_dot4(w1, q.y, gla_dot4(w0, q.x, GL_MBASE))) - GL_MBASEF, o);
                            GL_NOW(o);
                        }
                    }
                }
        }
        // The scale of the unit, and the mins: a quarter of their sum in each lane.
        if (TAIL)
#pragma unroll
            for (int c = 0; c < CG; ++c) {
                GL_ORDER();
                if (c + 1 < CG) ask_z(u, c + 1);
#pragma unroll
                for (int n = 0; n < 8; ++n)
#pragma unroll
                    for (int m = 0; m < M; ++m)
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const float2 ab = x[m].h[i].ab(), v = z[c & 1].v[n];
                            float &o = sum[m][i][8*c + n];
                            if (WIDE) o = fmaf(ab.x*v.x, (float)C[m][i][8*c + n], o);
                            if constexpr (T::ONE) o = fmaf(-0.25f*ab.y, v.y, o);
                            else if constexpr (SUBS) {
                                const uint32_t mn = x[m].h[i].min4(t >> 1);
                                if (WIDE) o = fmaf(-ab.y*v.x, (float)(gla_dot4(mn, z[c & 1].p[n], 0)*(t & 1 ? 64 : 1)), o);
                                else { const uint32_t e = mn >> 16*(t & 1); o = fmaf(-ab.y*(float)(e & 0xFF), v.x, fmaf(-ab.y*(float)((e >> 8) & 0xFF), v.y, o)); }
                            }
                            GL_NOW(o);
                        }
            }
    }
}

// The same in order W.  A lane reads the activations of a column and gets the products of its row with 8 others.
template <int TY, bool WIDE, int M, int CG>
static __device__ __forceinline__ void gla_run_w(float (&sum)[M][(CG + 1)/2][8], const uint8_t *w, int64_t row, const gla_args &a, const gla_where &at, const uint32_t *lut) {
#if GLA_WMMA
    typedef gla_t<TY> T;
    constexpr int G = (CG + 1)/2, W = 2*GLA_HALVES, E = 8*G, R = WIDE ? 4 : 2;     // ranges of 16 columns; words of a half of a sub-block
    constexpr bool SUBS = T::MINS && !T::ONE, TAIL = WIDE || T::ONE;
    const int lane = at.lane, h = lane >> 4, nunits = a.nunits, all = WIDE ? (a.ncols + 7)/8 : CG;
    const int slot = gla_slot(lane & 15), yg = slot >> 3, yn = slot & 7;        // the column this lane reads
    if (at.u0 >= nunits) return;
    gla_wreg<TY> x[M], next[M];
    struct { uint32_t y[2][W], d[4]; float v[8]; } y[R];
    struct { float2 v[4]; uint4 p[4]; } z[2];
    uint32_t ww[2][M][2][2], v[M][2][W];
    int in[G], out[G];                                              // groups of 8 columns read and computed by the lane
#pragma unroll
    for (int c = 0; c < G; ++c) { in[c] = min(at.cb + 2*c + yg, all - 1); out[c] = min(at.cb + 2*c + h, all - 1); }
    const auto ask_y = [&](int u, int e) {
        const int s = e/G, c = e % G;
        const uint2 *const p = WIDE ? (const uint2 *)a.wide.q + ((int64_t)in[c]*nunits + u)*(GL_YW_INTS/2) + s*32 + 4*yn
                                    : (const uint2 *)(a.few + u*(GL_CG*GL_Y_INT4) + in[c]*GL_Y_INT4 + (s >> 1)*32 + 4*yn) + (s & 1);
#pragma unroll
        for (int k = 0; k < W; ++k) { const uint2 o = p[(WIDE ? 1 : 2)*(GLA_HALVES == 2 ? k : 2*h + k)]; y[e % R].y[0][k] = o.x; y[e % R].y[1][k] = o.y; }
        if (!WIDE)
#pragma unroll
            for (int n = 0; n < 4; ++n) y[e % R].d[n] = ((const uint32_t *)(a.few + u*(GL_CG*GL_Y_INT4) + out[c]*GL_Y_INT4 + 128))[n*8 + s];
        if (!WIDE && SUBS)
#pragma unroll
            for (int n = 0; n < 8; ++n) y[e % R].v[n] = a.subf[(int64_t)((u*GL_CG + out[c])*8 + n)*8 + s];
    };
    const auto ask_w = [&](const gla_wreg<TY> (&r)[M], int s) {
#pragma unroll
        for (int m = 0; m < M; ++m) { r[m].words(ww[s & 1][m][0], s, 0, lut); r[m].words(ww[s & 1][m][1], s, 1, lut); }
    };
    const auto ask_z = [&](int u, int e) {                          // 4 columns
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t col = ((int64_t)out[e >> 1]*nunits + u)*8 + 4*(e & 1) + j;
            if (WIDE) z[e & 1].v[j] = a.wide.s[col]; else z[e & 1].v[j].y = ((const float *)(a.few + u*(GL_CG*GL_Y_INT4) + out[e >> 1]*GL_Y_INT4 + 136))[4*(e & 1) + j];
            if (WIDE && SUBS) z[e & 1].p[j] = ((const uint4 *)a.subw)[col];
        }
    };
#pragma unroll
    for (int m = 0; m < M; ++m) next[m].load(w + m*row + (int64_t)at.u0*T::REC, lane);
    ask_w(next, 0);
#pragma unroll
    for (int e = 0; e < R - 1; ++e) ask_y(at.u0, e);
#pragma unroll 1
    for (int u = at.u0; u < nunits; u += at.step) {
        const int un = min(u + at.step, nunits - 1);
        GL_ORDER();
#pragma unroll
        for (int m = 0; m < M; ++m) { x[m] = next[m]; next[m].load(w + m*row + (int64_t)un*T::REC, lane); }
        int C[M][G][8] = {}; float F[M][G][8] = {};
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const int s = e/G, c = e % G;
            GL_ORDER();
            if (e + R - 1 < E) ask_y(u, e + R - 1); else ask_y(un, e + R - 1 - E);
            if (!c) {
#pragma unroll
                for (int m = 0; m < M; ++m) { gla_both(v[m][0], ww[s & 1][m][0], h); gla_both(v[m][1], ww[s & 1][m][1], h); }
                if (s < 7) ask_w(x, s + 1); else ask_w(next, 0);
            }
            if (TAIL && e == E - 2) ask_z(u, 0);
            const auto &q = y[e % R];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const int k0 = x[m].h.scale(s, 0), k1 = T::HALF ? x[m].h.scale(s, 1) : k0;
                const float2 ab = x[m].h.ab();
                if constexpr (WIDE && T::ONE) {
                    gla_wmma_i8(C[m][c], q.y[0], v[m][0]); gla_wmma_i8(C[m][c], q.y[1], v[m][1]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) GL_NOW(C[m][c][j]);
                } else {
                    constexpr int B = WIDE ? 0 : GL_MBASE, H = T::HALF ? 2 : 1;
#pragma unroll
                    for (int i = 0; i < H; ++i) {
                        int o[8] = {B, B, B, B, B, B, B, B};
                        gla_wmma_i8(o, q.y[i], v[m][i]);
                        if (H == 1) gla_wmma_i8(o, q.y[1], v[m][1]);
                        const int k = i ? k1 : k0;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (WIDE) { C[m][c][j] += k*o[j]; GL_NOW(C[m][c][j]); continue; }
                            const float2 d = __half22float2(*(const half2 *)&q.d[j >> 1]);
                            const float dy = j & 1 ? d.y : d.x, r = __int_as_float(o[j]) - GL_MBASEF;
                            if (T::ONE) F[m][c][j] = fmaf(dy, r, F[m][c][j]); else sum[m][c][j] = fmaf(ab.x*(1.0f/GL_DUP)*(float)k*dy, r, sum[m][c][j]);
                            if (T::ONE) GL_NOW(F[m][c][j]); else GL_NOW(sum[m][c][j]);
                        }
                    }
                }
                if constexpr (SUBS && !WIDE) {
                    const float b = -ab.y*(float)((x[m].h.min4(s >> 2) >> 8*(s & 3)) & 0xFF);
#pragma unroll
                    for (int j = 0; j < 8; ++j) { sum[m][c][j] = fmaf(b, q.v[j], sum[m][c][j]); GL_NOW(sum[m][c][j]); }
                }
            }
        }
        if (TAIL)
#pragma unroll
            for (int e = 0; e < 2*G; ++e) {
                GL_ORDER();
                if (e + 1 < 2*G) ask_z(u, e + 1);
                const int c = e >> 1;
#pragma unroll
                for (int k = 0; k < 4; ++k)
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const int j = 4*(e & 1) + k;
                        const float2 ab = x[m].h.ab(), n = z[e & 1].v[k];
                        float o = sum[m][c][j];
                        if (WIDE) o = fmaf(ab.x*n.x, (float)C[m][c][j], o); else o = fmaf(ab.x*(1.0f/GL_DUP), F[m][c][j], o);
                        if constexpr (T::ONE) o = fmaf(-ab.y, n.y, o);
                        else if constexpr (SUBS) {
                            const uint4 p = z[e & 1].p[k];
                            const uint32_t m0 = x[m].h.min4(0), m1 = x[m].h.min4(1);
                            o = fmaf(-ab.y*n.x, (float)(gla_dot4(m1, p.z, gla_dot4(m0, p.x, 0)) + 64*gla_dot4(m1, p.w, gla_dot4(m0, p.y, 0))), o);
                        }
                        GL_NOW(o);
                        sum[m][c][j] = o;
                    }
            }
    }
#endif
}

// Formats in one kernel: 0 GL_R4 alone; 1 also Q4_K and IQ3_S; 2 the seven types of low.h without mins; 3 its nine types.  Fewer types,
// fewer registers: in the 2.5-bit file only q, k and v have mins.
template <int FAM, typename F> static __device__ __forceinline__ void gla_as(int type, F f) {
    if constexpr (FAM >= 100) f(gl_int<FAM - 100>());                // one type, to look at its code
    else if constexpr (FAM == 3) gl_low_as(type, f);
    else if constexpr (FAM == 2) switch (type) {
        case GL_1S: f(gl_int<GL_1S>()); break; case GL_2XXS: f(gl_int<GL_2XXS>()); break; case GL_2XS: f(gl_int<GL_2XS>()); break; case GL_2S: f(gl_int<GL_2S>()); break;
        case GL_3XXS: f(gl_int<GL_3XXS>()); break; case GL_3S: f(gl_int<GL_3S>()); break; case GL_4XS: f(gl_int<GL_4XS>()); break;
    }
    else if constexpr (FAM == 1) switch (type) {
        case GL_R4: f(gl_int<GL_R4>()); break; case GL_3S: f(gl_int<GL_3S>()); break; case GL_Q4K: f(gl_int<GL_Q4K>()); break;
    } else f(gl_int<GL_R4>());
}
// The family that has all the types of a product; -1: none does.
static int gla_family(const gla_args &a) {
    bool one = false, low = false, mins = false, more = false;
    for (int i = 0; i < a.nseg; ++i) { const int t = a.s[i].type; one |= t == GL_R4; mins |= gla_mins(t); more |= t != GL_R4; low |= t != GL_R4 && t != GL_3S && t != GL_Q4K; }
    return low ? (one ? -1 : mins ? 3 : 2) : more ? 1 : 0;
}

// Shared memory of a block.
template <int ORD, int M, int CG> static int gla_smem(int waves, int slots) { return (waves - slots)*(ORD == GLA_D ? M*CG*4 : M*((CG + 1)/2)*8)*32*4; }

template <int FAM, int ORD, bool WIDE, int M, int CG>
static __global__ GLA_CU __launch_bounds__(GLA_MAXWAVES*32) void gla_mul(const gla_args a) {
    constexpr bool D = ORD == GLA_D;
    constexpr int G = (CG + 1)/2, NF = D ? M*CG*4 : M*G*8;
    extern __shared__ __align__(16) char smem[];   // with shares, [wave past the first share][NF][lane]: gla_smem
    float (*const z)[NF][32] = (float (*)[NF][32])smem;
    const int lane = threadIdx.x & 31, warp = gla_same(threadIdx.x >> 5), waves = blockDim.x >> 5;
    const int mats = a.glu ? 2 : 1, shares = a.shares*mats, slots = waves/shares, share = warp/slots, slot = warp % slots;
    const int ranges = WIDE ? (a.ncols + 8*CG - 1)/(8*CG) : 1, across = WIDE ? a.across : 1, blocks = (ranges + across - 1)/across;
    const int range = blockIdx.x % blocks*across + slot % across;
    int tile = (blockIdx.x/blocks*(slots/across) + slot/across)*M, sg = 0;
    if (!a.glu) while (sg < a.nseg - 1 && tile >= a.s[sg].ntiles) tile -= a.s[sg++].ntiles;
    const bool on = tile < a.s[sg].ntiles && range < ranges && share < shares;
    float f[NF];
#pragma unroll
    for (int i = 0; i < NF; ++i) f[i] = 0.0f;
    if (on) {
        const gla_seg &sm = a.s[sg + (a.glu ? share & 1 : 0)];
        const gla_where at = {range*CG, share/mats, a.shares, lane};
        const int type = gla_same(sm.type), k = gl_low_slot(type);
        const uint32_t *const lut = (const uint32_t *)gl_low_tab[k < 0 ? 0 : k];
        gla_as<FAM>(type, [&](auto ty) {
            constexpr int TY = decltype(ty)::value;
            const int64_t row = (int64_t)a.nunits*gla_t<TY>::REC;
            const uint8_t *const w = (const uint8_t *)sm.w + tile*row;
            if constexpr (D) {
                float s[M][2][CG*8];
#pragma unroll
                for (int i = 0; i < NF*4; ++i) s[i/(CG*16)][i/(CG*8) & 1][i % (CG*8)] = 0.0f;
                gla_run_d<TY, WIDE, M, CG>(s, w, row, a, at, lut);
#pragma unroll
                for (int m = 0; m < M; ++m)
#pragma unroll
                    for (int i = 0; i < 2; ++i) {                   // lane t keeps the columns 4j + t
                        float h[CG*4];
#pragma unroll
                        for (int j = 0; j < CG*4; ++j) { const float e = s[m][i][2*j], o = s[m][i][2*j + 1]; h[j] = (lane & 1 ? o : e) + gla_shfl_xor(lane & 1 ? e : o, 1); }
#pragma unroll
                        for (int j = 0; j < CG*2; ++j) f[(m*2 + i)*CG*2 + j] = (lane & 2 ? h[2*j + 1] : h[2*j]) + gla_shfl_xor(lane & 2 ? h[2*j] : h[2*j + 1], 2);
                    }
            } else gla_run_w<TY, WIDE, M, CG>(*(float (*)[M][G][8])f, w, row, a, at, lut);
        });
    }
    if (shares > 1) {
        if (share)
#pragma unroll
            for (int i = 0; i < NF; ++i) z[warp - slots][i][lane] = f[i];
        __syncthreads();
        if (share) return;
        for (int s = mats; s < shares; s += mats)
#pragma unroll
            for (int i = 0; i < NF; ++i) f[i] += z[(s - 1)*slots + slot][i][lane];
        if (a.glu)
#pragma unroll
            for (int i = 0; i < NF; ++i) {
                float gate = z[slot][i][lane];
                for (int s = 3; s < shares; s += 2) gate += z[(s - 1)*slots + slot][i][lane];
                f[i] *= gl_silu(gate);
            }
    }
    if (!on) return;
    float *const dst = a.s[sg].dst;
    const int64_t nrows = (int64_t)a.s[sg].ntiles*16;
#pragma unroll
    for (int i = 0; i < NF; ++i) {
        const int m = i/(NF/M), k = i % (NF/M);
        const int r = tile*16 + m*16 + (D ? (lane >> 2) + 8*(k/(CG*2)) : lane & 15);
        const int col = range*CG*8 + (D ? 4*(k % (CG*2)) + (lane & 3) : (2*(k >> 3) + (lane >> 4))*8 + (k & 7));
        if (col < a.ncols) dst[col*nrows + r] = f[i];
    }
}

// Maxima of the chunks of 64 tokens, for gl_topk.  Block: 256 chunks of a row, a lane reads a chunk.
static __global__ void gla_max(const float *x, float *mx) {
    const int c = blockIdx.x*256 + threadIdx.x, row = blockIdx.y;
    if (c >= GL_VOCAB/64) return;
    const float4 *const p = (const float4 *)(x + (int64_t)row*GL_VOCAB + c*64);
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) { const float4 v = p[i]; m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w))); }
    mx[(int64_t)row*(GL_VOCAB/64) + c] = m;
}
