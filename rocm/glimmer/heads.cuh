// Attention of a wave over tiles of 32 keys, for the text (gl_attn) and the images (gl_v_attn): 16 queries of HD values, a running
// softmax.  Keys and values lie in shared memory:
//   keys    [key][piece of 8 values]          a piece c at c ^ (key/2 % 8)
//   values  [pair of keys][piece of 4 values] words of the two keys for a value, a piece c at c ^ (pair % 8)
// so that the 32 lanes read 32 banks.
// GLA_D, dot2: lane 4g+t has the queries g and g+8 and a quarter of the values.  GLA_W, WMMA: a lane has a query, and of the results
// 8 keys, or 8 values, of 16.
#pragma once

enum { GLA_D = 0, GLA_W = 1 };              // the two ways to multiply: dot4 and dot2, WMMA
#define GLA_KT 32
struct gla_tiles { uint4 k[GLA_KT][16]; uint4 v[GLA_KT/2][32]; };        // keys as halves, 8 to a uint4; values as pairs, 4 to a uint4

// A thread brings values 8*n.. of a key or of a value vector, as words of two halves.
template <int N> static __device__ __forceinline__ void gla_put_key(gla_tiles &m, int key, int at, const uint32_t (&h)[N]) {
#pragma unroll
    for (int c = 0; c < N/4; ++c) m.k[key][(at/8 + c) ^ ((key >> 1) & 7)] = make_uint4(h[4*c], h[4*c + 1], h[4*c + 2], h[4*c + 3]);
}
// The lanes of keys 2p and 2p + 1 are 4 apart: each takes half of the values of the pair.
template <int N> static __device__ __forceinline__ void gla_put_value(gla_tiles &m, int key, int at, const uint32_t (&h)[N]) {
    const int odd = key & 1;
    uint32_t w[N];                              // of the values of this half, the word of this key and the one of the other
#pragma unroll
    for (int i = 0; i < N/2; ++i) {
        const uint32_t lo = h[i], hi = h[N/2 + i], got = gla_shfl_xor(odd ? lo : hi, 4), own = odd ? hi : lo;
        const uint32_t a = odd ? got : own, b = odd ? own : got;        // key 2p, key 2p + 1
        w[2*i] = (a & 0xFFFFu) | b << 16; w[2*i + 1] = a >> 16 | (b & 0xFFFF0000u);
    }
#pragma unroll
    for (int c = 0; c < N/4; ++c) m.v[key >> 1][(at/4 + (odd ? N/4 : 0) + c) ^ ((key >> 1) & 7)] = make_uint4(w[4*c], w[4*c + 1], w[4*c + 2], w[4*c + 3]);
}
static __device__ __forceinline__ float gla_all4(float v) { v += gla_shfl_xor(v, 1); return v + gla_shfl_xor(v, 2); }

template <int HD, int ORD> struct gla_heads {
    static constexpr bool D = ORD == GLA_D;
    static constexpr int NQ = D ? 2 : 1, NW = D ? HD/8 : HD/4*GLA_HALVES, NO = D ? HD/4 : HD/2;
    uint32_t q[NQ][NW]; float o[NQ][NO], mx[NQ], ss[NQ];
    int lane, g, t, h;
    static __device__ __forceinline__ int query(int lane, int i) { return D ? (lane >> 2) + 8*i : lane & 15; }
    // src[i]: the HD halves of query(lane, i)
    __device__ __forceinline__ void start(int l, const uint32_t *const (&src)[NQ]) {
        lane = l; g = l >> 2; t = l & 3; h = l >> 4;
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            mx[i] = -1e30f; ss[i] = 0.0f;
#pragma unroll
            for (int j = 0; j < NO; ++j) o[i][j] = 0.0f;
            if constexpr (D)
#pragma unroll
                for (int j = 0; j < NW; ++j) q[i][j] = src[i][4*j + t];
            else
#pragma unroll
                for (int j = 0; j < NW; j += 4) {       // [16 values][half][4 words]
                    const uint4 v = ((const uint4 *)src[i])[GLA_HALVES == 2 ? j/4 : j/2 + h];
                    q[i][j] = v.x; q[i][j + 1] = v.y; q[i][j + 2] = v.z; q[i][j + 3] = v.w;
                }
        }
    }
    // sees(i, key): whether query i sees a key of the tile
    template <typename F> __device__ __forceinline__ void tile(const gla_tiles &m, float scale, F sees) {
        constexpr int NS = D ? 32 : 16;
        float s[NQ][NS], mn[NQ], f[NQ], sum[NQ]; int key[NS];
        if constexpr (D) {
#pragma unroll
            for (int n = 0; n < NS; ++n) {
                if (!(n & 1)) GL_ORDER();
                int x = g;
                GL_NOW(x);                      // or the places of all the keys wait in registers
                key[n] = 2*(((n >> 1) & 8) | (((n >> 1) & 7) ^ x)) + (n & 1);
                float p[NQ];
#pragma unroll
                for (int i = 0; i < NQ; ++i) p[i] = 0.0f;
#pragma unroll
                for (int j = 0; j < NW; ++j) {
                    const uint32_t w = ((const uint32_t *)&m.k[key[n]][j ^ ((key[n] >> 1) & 7)])[t];
#pragma unroll
                    for (int i = 0; i < NQ; ++i) p[i] = gla_dot2(q[i][j], w, p[i]);
                }
#pragma unroll
                for (int i = 0; i < NQ; ++i) { s[i][n] = gla_all4(p[i]); GL_NOW(s[i][n]); }
            }
        } else {
            const int mine = gla_slot(lane & 15);
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                float c[8] = {};
                const int k = 16*kt + mine;
#pragma unroll
                for (int b = 0; b < HD/16; ++b) {
                    GL_ORDER();
                    uint32_t a[4*GLA_HALVES];
#pragma unroll
                    for (int e = 0; e < GLA_HALVES; ++e) { const uint4 v = m.k[k][(2*b + (GLA_HALVES == 2 ? e : h)) ^ ((k >> 1) & 7)]; a[4*e] = v.x; a[4*e + 1] = v.y; a[4*e + 2] = v.z; a[4*e + 3] = v.w; }
                    gla_wmma_f16(c, a, q[0] + b*4*GLA_HALVES);
#pragma unroll
                    for (int j = 0; j < 8; ++j) GL_NOW(c[j]);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) { s[0][8*kt + j] = c[j]; key[8*kt + j] = 16*kt + 8*h + j; }
            }
        }
        uint32_t p[NQ][NS/2];
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            mn[i] = mx[i];
#pragma unroll
            for (int n = 0; n < NS; ++n) { s[i][n] = sees(i, key[n]) ? s[i][n]*scale : -1e30f; mn[i] = fmaxf(mn[i], s[i][n]); }
            if (!D) mn[i] = fmaxf(mn[i], gla_shfl_xor(mn[i], 16));
            f[i] = expf(mx[i] - mn[i]); mx[i] = mn[i]; sum[i] = 0.0f;
#pragma unroll
            for (int n = 0; n < NS; ++n) { s[i][n] = s[i][n] <= -1e30f ? 0.0f : expf(s[i][n] - mn[i]); sum[i] += s[i][n]; }
            if (!D) sum[i] += gla_shfl_xor(sum[i], 16);
            ss[i] = ss[i]*f[i] + sum[i];
#pragma unroll
            for (int n = 0; n < NS/2; ++n) p[i][n] = gl_h2(s[i][2*n], s[i][2*n + 1]);
#pragma unroll
            for (int j = 0; j < NO; ++j) o[i][j] *= f[i];
        }
        if constexpr (D) {
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                GL_ORDER();
                int x = g;
                GL_NOW(x);
                const int pair = (n & 8) | ((n & 7) ^ x);
#pragma unroll
                for (int j = 0; j < NO; ++j) {
                    const uint32_t w = ((const uint32_t *)&m.v[pair][j ^ (pair & 7)])[t];
#pragma unroll
                    for (int i = 0; i < NQ; ++i) { o[i][j] = gla_dot2(p[i][n], w, o[i][j]); GL_NOW(o[i][j]); }
                }
            }
        } else {
            const int mine = gla_slot(lane & 15);
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                uint32_t b[4*GLA_HALVES];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t own = p[0][4*kt + e];
                    b[e] = own;
                    if constexpr (GLA_HALVES == 2) { const uint32_t other = gla_shfl_xor(own, 16); b[e] = h ? other : own; b[4*(GLA_HALVES - 1) + e] = h ? own : other; }
                }
#pragma unroll
                for (int d = 0; d < HD/16; ++d) {
                    GL_ORDER();
                    uint32_t a[4*GLA_HALVES];
#pragma unroll
                    for (int e = 0; e < 4*GLA_HALVES; ++e) {
                        const int pair = 8*kt + (GLA_HALVES == 2 ? e : 4*h + e), dim = 16*d + mine;
                        a[e] = ((const uint32_t *)&m.v[pair][(dim >> 2) ^ (pair & 7)])[dim & 3];
                    }
                    gla_wmma_f16(*(float (*)[8])&o[0][8*d], a, b);
#pragma unroll
                    for (int j = 0; j < 8; ++j) GL_NOW(o[0][8*d + j]);
                }
            }
        }
    }
    // The results of query(lane, i), times `by`, as HD halves.
    __device__ __forceinline__ void store(int i, half *to, float by) const {
        if constexpr (D)
#pragma unroll
            for (int j = 0; j < NO; ++j) to[4*j + t] = __float2half_rn(o[i][j]*by);
        else
#pragma unroll
            for (int j = 0; j < NO; j += 8) ((uint4 *)to)[j/4 + h] = make_uint4(gl_h2(o[i][j]*by, o[i][j + 1]*by), gl_h2(o[i][j + 2]*by, o[i][j + 3]*by),
                gl_h2(o[i][j + 4]*by, o[i][j + 5]*by), gl_h2(o[i][j + 6]*by, o[i][j + 7]*by));
    }
};
