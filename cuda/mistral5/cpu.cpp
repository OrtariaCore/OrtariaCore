#include "cpu.h"
#include "pack.h"
#include "act.h"
#include <atomic>
#include <thread>
#include <mutex>
#include <condition_variable>
#if defined(__x86_64__)
#include <immintrin.h>
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "../mmq/ggml-common.h"
#pragma GCC push_options
#pragma GCC target("avx2,fma,bmi,bmi2,f16c,popcnt")
#define IN static inline __attribute__((always_inline))

namespace {
enum { FE = 4096, LD = 768, MAXC = 4, AHEAD = 2 /* records asked for in advance */ };
template <int TY> struct tr;                       // N: bits for 8 weights, IDX: bits of an index, SGN: bits of signs
template <> struct tr<M5R_IQ2_XXS> { enum { N = 15, IDX = 8,  SGN = 7, HALF = 0 }; static constexpr float D = 0.125f; };
template <> struct tr<M5R_IQ2_XS>  { enum { N = 16, IDX = 9,  SGN = 7, HALF = 1 }; static constexpr float D = 0.125f; };
template <> struct tr<M5R_IQ2_S>   { enum { N = 18, IDX = 10, SGN = 8, HALF = 1 }; static constexpr float D = 0.125f; };
template <> struct tr<M5R_IQ3_XXS> { enum { N = 23, IDX = 8,  SGN = 7, HALF = 0 }; static constexpr float D = 0.25f; };
template <> struct tr<M5R_IQ3_S>   { enum { N = 26, IDX = 9,  SGN = 8, HALF = 0 }; static constexpr float D = 1.0f; };
template <> struct tr<M5R_IQ1_M>   { enum { N = 12, IDX = 11, SGN = 0, HALF = 1 }; static constexpr float D = 0.125f; };
template <> struct tr<M5R_IQ1_S>   { enum { N = 11, IDX = 11, SGN = 0, HALF = 0 }; static constexpr float D = 0.125f; };

// 8 weights with their signs, by code: 32, 256 and 512 KiB, which a core keeps in its second cache
alignas(4096) uint64_t g_1m[4096], g_2xxs[32768], g_2xs[65536];
alignas(64) uint64_t g_1s[2][2048];
// 64 bits of a row from bit a.  Words are read 8 bytes at a time, as they were stored: anything else waits for the store.
IN uint64_t bits(const uint64_t *w, int a) { const int i = a >> 6, r = a & 63; return r ? w[i] >> r | w[i + 1] << (64 - r) : w[i]; }
IN uint64_t at64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
IN uint32_t at32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
IN uint32_t even8(uint32_t s7) {                   // 4 times 7 bits -> 4 bytes with an even number of ones
    const uint32_t x = _pdep_u32(s7, 0x7F7F7F7Fu); uint32_t y = x ^ (x >> 4); y ^= y >> 2; y ^= y >> 1;
    return x | (y & 0x01010101u) << 7;
}
IN __m256i set64(uint64_t a, uint64_t b, uint64_t c, uint64_t d) { return _mm256_set_epi64x((long long)d, (long long)c, (long long)b, (long long)a); }
IN __m256i negate(__m256i g, uint32_t s) {         // bit i of s: weight i is negative
    const __m256i sel = _mm256_setr_epi64x(0, 0x0101010101010101ll, 0x0202020202020202ll, 0x0303030303030303ll), bit = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    const __m256i m = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)s), sel), bit), bit);
    return _mm256_sub_epi8(_mm256_xor_si256(g, m), m);
}
// 32 weights from their 4 codes.  p: the words of the row in order; b: which 32.
template <int TY> IN __m256i weights(const uint64_t *w, int b, uint32_t sc) {
    using t = tr<TY>;
    constexpr int N = t::N; constexpr uint64_t IM = (1u << t::IDX) - 1;
    const int at = 4*N*b;
    if constexpr (N <= 16) {
        const uint64_t v = bits(w, at), M = (1u << N) - 1;
        const uint64_t *const G = TY == M5R_IQ1_S ? g_1s[(sc >> (24 + b)) & 1] : TY == M5R_IQ1_M ? g_1m : TY == M5R_IQ2_XXS ? g_2xxs : g_2xs;
        return set64(G[v & M], G[(v >> N) & M], G[(v >> 2*N) & M], G[(v >> 3*N) & M]);
    } else if constexpr (N == 18) {
        const uint64_t v = bits(w, at), u = bits(w, at + 54);
        const uint32_t s = (uint32_t)(_pext_u64(v, 255ull << 10 | 255ull << 28 | 255ull << 46) | ((u >> 10) & 255) << 24);
        return negate(set64(iq2s_grid[v & IM], iq2s_grid[(v >> 18) & IM], iq2s_grid[(v >> 36) & IM], iq2s_grid[u & IM]), s);
    } else {                                                                                   // 2 indices of 4 weights in a code
        const uint32_t *const G = TY == M5R_IQ3_XXS ? iq3xxs_grid : iq3s_grid;
        const uint64_t v = bits(w, at), u = bits(w, at + 2*N);
        constexpr int I = t::IDX; constexpr uint64_t SM = ((1ull << t::SGN) - 1) << 2*I;
        const uint32_t s = (uint32_t)(_pext_u64(v, SM | SM << N) | _pext_u64(u, SM | SM << N) << 2*t::SGN);
        const __m128i lo = _mm_set_epi32((int)G[(v >> (N + I)) & IM], (int)G[(v >> N) & IM], (int)G[(v >> I) & IM], (int)G[v & IM]);
        const __m128i hi = _mm_set_epi32((int)G[(u >> (N + I)) & IM], (int)G[(u >> N) & IM], (int)G[(u >> I) & IM], (int)G[u & IM]);
        return negate(_mm256_set_m128i(hi, lo), t::SGN == 7 ? even8(s) : s);
    }
}
IN __m256 odd(__m256i n) { return _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_add_epi32(n, n), _mm256_set1_epi32(1))); }
IN void transpose8(__m256 (&m)[8]) {
    __m256 a[8], b[8];
    for (int i = 0; i < 8; i += 2) { a[i] = _mm256_unpacklo_ps(m[i], m[i + 1]); a[i + 1] = _mm256_unpackhi_ps(m[i], m[i + 1]); }
    for (int i = 0; i < 8; i += 4) { b[i] = _mm256_shuffle_ps(a[i], a[i + 2], 0x44); b[i + 1] = _mm256_shuffle_ps(a[i], a[i + 2], 0xEE); b[i + 2] = _mm256_shuffle_ps(a[i + 1], a[i + 3], 0x44); b[i + 3] = _mm256_shuffle_ps(a[i + 1], a[i + 3], 0xEE); }
    for (int i = 0; i < 4; ++i) { m[i] = _mm256_permute2f128_ps(b[i], b[i + 4], 0x20); m[i + 4] = _mm256_permute2f128_ps(b[i], b[i + 4], 0x31); }
}
// 8 int32 sums of 8 vectors: for each its low half, then its high half
IN void sums(const __m256i (&v)[8], __m256i &lo, __m256i &hi) {
    const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3])), b = _mm256_hadd_epi32(_mm256_hadd_epi32(v[4], v[5]), _mm256_hadd_epi32(v[6], v[7]));
    lo = _mm256_permute2x128_si256(a, b, 0x20); hi = _mm256_permute2x128_si256(a, b, 0x31);
}
struct token { const int8_t *q, *a; const float *s; };   // activations, their absolute values, scales: s[2*k] for 32 of them
// acc[k][32] += a record times the activations of k at column block cb
template <int TY, int NC> IN void record(const uint8_t *rec, const token *c, int cb, float (*acc)[32]) {
    using t = tr<TY>;
    constexpr int N = t::N, F = N & ~3;
    const uint8_t *const tail = rec + N*128;
    const __m256i one = _mm256_set1_epi16(1);
    const int rb = 32*(int)m5r_block_bytes(TY);
    for (int r8 = 0; r8 < 32; r8 += 8) {
        __m256 u[NC][8];
        for (int i = rb/4*(r8/8); i < rb/4*(r8/8 + 1); i += 64) _mm_prefetch((const char *)rec + AHEAD*rb + i, _MM_HINT_T0);
        for (int i = 0; i < 8; ++i) {
            const int r = r8 + i;
            uint64_t w[N/2 + 2];
#pragma GCC unroll 8
            for (int j = 0; j < F; j += 4) { w[j/2] = at64(rec + j*128 + r*16); w[j/2 + 1] = at64(rec + j*128 + r*16 + 8); }
            if (N & 2) w[F/2] = at64(rec + F*128 + r*8);
            if (N & 1) w[N/2] = at32(rec + (N & ~1)*128 + r*4);
            w[(N + 1)/2] = 0;
            uint64_t sc;
            if constexpr (TY == M5R_IQ2_XS || TY == M5R_IQ2_S) sc = at64(tail + 8*r);
            else if constexpr (TY == M5R_IQ1_M) { uint16_t h; memcpy(&h, tail + 128 + 2*r, 2); sc = at32(tail + 4*r) | (uint64_t)h << 32; }
            else sc = at32(tail + 4*r);
            __m256i p[NC][8];
#pragma GCC unroll 8
            for (int b = 0; b < 8; ++b) {
                const __m256i v = weights<TY>(w, b, (uint32_t)sc);
#pragma GCC unroll 4
                for (int k = 0; k < NC; ++k) {
                    const __m256i q = _mm256_loadu_si256((const __m256i *)(c[k].q + cb*256 + b*32)), a = _mm256_loadu_si256((const __m256i *)(c[k].a + cb*256 + b*32));
                    p[k][b] = _mm256_madd_epi16(_mm256_maddubs_epi16(a, _mm256_sign_epi8(v, q)), one);
                }
            }
            __m256 f0, f1 = _mm256_setzero_ps();
            if constexpr (t::HALF) {
                uint64_t e, o;
                if constexpr (TY == M5R_IQ1_M) { e = _pdep_u64(_pext_u64(sc, 0x1C71C71C71C7ull), 0x0707070707070707ull); o = _pdep_u64(_pext_u64(sc, 0xE38E38E38E38ull), 0x0707070707070707ull); }
                else { e = sc & 0x0F0F0F0F0F0F0F0Full; o = (sc >> 4) & 0x0F0F0F0F0F0F0F0Full; }
                f0 = odd(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)e))); f1 = odd(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)o)));
            } else f0 = odd(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)(TY == M5R_IQ1_S ? _pdep_u64(sc & 0xFFFFFF, 0x0707070707070707ull) : _pdep_u64(sc, 0x0F0F0F0F0F0F0F0Full)))));
            for (int k = 0; k < NC; ++k) {
                __m256i lo, hi; sums(p[k], lo, hi);
                if constexpr (t::HALF) u[k][i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi), f1, _mm256_mul_ps(_mm256_cvtepi32_ps(lo), f0));
                else u[k][i] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(lo, hi)), f0);
            }
        }
        const uint8_t *const dp = tail + (TY == M5R_IQ2_XS || TY == M5R_IQ2_S ? 256 : TY == M5R_IQ1_M ? 192 : 128) + 2*r8;
        const __m256 d = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)dp)), _mm256_set1_ps(t::D));
        for (int k = 0; k < NC; ++k) {
            transpose8(u[k]);
            __m256 s = _mm256_setzero_ps();
            for (int b = 0; b < 8; ++b) s = _mm256_fmadd_ps(_mm256_set1_ps(c[k].s[2*(cb*8 + b)]), u[k][b], s);
            _mm256_storeu_ps(acc[k] + r8, _mm256_fmadd_ps(d, s, _mm256_loadu_ps(acc[k] + r8)));
        }
    }
}
IN __m256 sqrelu8(__m256 x, float c, float ic) {
    const __m256 one = _mm256_set1_ps(1.0f), R = _mm256_set1_ps(M5A_ROUND);
    const __m256 z = _mm256_min_ps(_mm256_mul_ps(x, _mm256_set1_ps(ic)), _mm256_set1_ps(10.0f)), t = _mm256_fmadd_ps(z, _mm256_set1_ps(M5A_L2E2), R), n = _mm256_sub_ps(t, R);
    const __m256 s = _mm256_fmadd_ps(n, _mm256_set1_ps(M5A_LN2LO), _mm256_fmadd_ps(n, _mm256_set1_ps(M5A_LN2HI), _mm256_mul_ps(_mm256_set1_ps(-2.0f), z)));
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(M5A_C6), s, _mm256_set1_ps(M5A_C5));
    p = _mm256_fmadd_ps(p, s, _mm256_set1_ps(M5A_C4)); p = _mm256_fmadd_ps(p, s, _mm256_set1_ps(M5A_C3)); p = _mm256_fmadd_ps(p, s, _mm256_set1_ps(0.5f)); p = _mm256_fmadd_ps(p, s, one);
    const __m256 k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(_mm256_set1_epi32(127), _mm256_and_si256(_mm256_castps_si256(t), _mm256_set1_epi32(63))), 23));
    const __m256 m = _mm256_fmadd_ps(k, _mm256_mul_ps(p, s), _mm256_sub_ps(k, one));
    const __m256 v = _mm256_mul_ps(_mm256_set1_ps(c), _mm256_div_ps(_mm256_xor_ps(m, _mm256_set1_ps(-0.0f)), _mm256_add_ps(_mm256_set1_ps(2.0f), m)));
    return _mm256_and_ps(_mm256_mul_ps(v, v), _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_GT_OQ));
}
// 32 rows of the up product, for the pairs of an expert
template <int TY, int NC> void up_nc(const uint8_t *w, const token *c, int tile, float clamp, int8_t **h, float **hs) {
    constexpr int RB = 32; const int rb = RB*(int)m5r_block_bytes(TY);
    alignas(32) float acc[NC][32] = {};
    for (int r = 0; r < 3; ++r) record<TY, NC>(w + (tile*3 + r)*rb, c, r, acc);
    for (int k = 0; k < NC; ++k) {
        __m256 v[4]; __m256 m = _mm256_setzero_ps();
        for (int i = 0; i < 4; ++i) { v[i] = sqrelu8(_mm256_load_ps(acc[k] + 8*i), clamp, 1.0f/clamp); m = _mm256_max_ps(m, v[i]); }
        alignas(32) float z[8]; _mm256_store_ps(z, m); float top = 0.0f; for (float x : z) top = x > top ? x : top;
        const __m256 r = _mm256_set1_ps(top > 0.0f ? 127.0f/top : 0.0f); __m256i n[4];
        for (int i = 0; i < 4; ++i) n[i] = _mm256_cvtps_epi32(_mm256_mul_ps(v[i], r));
        const __m256i b = _mm256_packs_epi16(_mm256_packs_epi32(n[0], n[1]), _mm256_packs_epi32(n[2], n[3]));
        _mm256_store_si256((__m256i *)(h[k] + tile*32), _mm256_permutevar8x32_epi32(b, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
        hs[k][2*tile] = top*(1.0f/127.0f); hs[k][2*tile + 1] = 0.0f;
    }
}
// 32 rows of the down product.  The card adds 8 partial sums, of records i and i + 8.
template <int TY, int NC> void down_nc(const uint8_t *w, const token *c, int tile, float **out) {
    const int rb = 32*(int)m5r_block_bytes(TY);
    alignas(32) float v[NC][32];
    for (int i = 0; i < 8; ++i) {
        alignas(32) float acc[NC][32] = {};
        record<TY, NC>(w + (tile*16 + i)*rb, c, i, acc); record<TY, NC>(w + (tile*16 + i + 8)*rb, c, i + 8, acc);
        for (int k = 0; k < NC; ++k) for (int l = 0; l < 32; ++l) v[k][l] = i ? v[k][l] + acc[k][l] : acc[k][l];
    }
    for (int k = 0; k < NC; ++k) memcpy(out[k] + tile*32, v[k], sizeof v[k]);
}
#define TYPES(X) X(M5R_IQ1_S) X(M5R_IQ1_M) X(M5R_IQ2_XXS) X(M5R_IQ2_XS) X(M5R_IQ2_S) X(M5R_IQ3_XXS) X(M5R_IQ3_S)
void up_tile(int ty, const uint8_t *w, const token *c, int nc, int tile, float clamp, int8_t **h, float **hs) {
    switch (ty) {
#define X(t) case t: nc == 1 ? up_nc<t, 1>(w, c, tile, clamp, h, hs) : nc == 2 ? up_nc<t, 2>(w, c, tile, clamp, h, hs) : nc == 3 ? up_nc<t, 3>(w, c, tile, clamp, h, hs) : up_nc<t, 4>(w, c, tile, clamp, h, hs); break;
    TYPES(X)
#undef X
    }
}
void down_tile(int ty, const uint8_t *w, const token *c, int nc, int tile, float **out) {
    switch (ty) {
#define X(t) case t: nc == 1 ? down_nc<t, 1>(w, c, tile, out) : nc == 2 ? down_nc<t, 2>(w, c, tile, out) : nc == 3 ? down_nc<t, 3>(w, c, tile, out) : down_nc<t, 4>(w, c, tile, out); break;
    TYPES(X)
#undef X
    }
}

// ---- Helpers.  A batch is a list of small tasks taken from one counter: the up tiles of all the experts, then their down tiles.
enum { MAXJ = 64, UPS = FE/32, DOWNS = LD/32, STEP = 8 /* up tiles of a task */, UT = UPS/STEP };
struct batch {
    m5cpu_job j[MAXJ]; int n, ut, dt, K; const int8_t *q; const float *s; float clamp, *out; volatile int *done; int value;
    alignas(64) int8_t qa[MAXC][LD];
    std::atomic<int> left_up[MAXJ];
};
batch g_b;
alignas(64) int8_t g_h[MAXJ][MAXC][FE]; alignas(64) float g_hs[MAXJ][MAXC][2*FE/32];
alignas(64) std::atomic<uint64_t> g_next;          // batch << 32 | task
alignas(64) std::atomic<int> g_left;               // tasks not finished
alignas(64) std::atomic<uint32_t> g_epoch;
std::mutex &g_mu = *new std::mutex; std::condition_variable &g_cv = *new std::condition_variable;    // never destroyed: helpers may sleep on them at exit
 std::atomic<int> g_asleep; int g_threads;

IN void pause_() { _mm_pause(); }
void do_up(const batch &b, int j, int u) {
    const m5cpu_job &x = b.j[j]; token c[MAXC]; int8_t *h[MAXC]; float *hs[MAXC];
    for (int k = 0; k < x.cnt; ++k) { const int t = x.pairs[k]/b.K; c[k] = {b.q + t*LD, b.qa[t], b.s + t*(LD/32)*2}; h[k] = g_h[j][k]; hs[k] = g_hs[j][k]; }
    for (int i = 0; i < STEP; ++i) up_tile(b.ut, x.up, c, x.cnt, u*STEP + i, b.clamp, h, hs);
}
void do_down(const batch &b, int j, int tile) {
    const m5cpu_job &x = b.j[j]; token c[MAXC]; float *out[MAXC];
    for (int k = 0; k < x.cnt; ++k) { c[k] = {g_h[j][k], g_h[j][k], g_hs[j][k]}; out[k] = b.out + (size_t)x.pairs[k]*LD; }   // squares: never negative
    down_tile(b.dt, x.dn, c, x.cnt, tile, out);
}
// Takes tasks of the running batch until none is left to take.
void work() {
    uint64_t v = g_next.load(std::memory_order_acquire);
    for (;;) {
        batch &b = g_b;
        const int i = (int)(uint32_t)v;
        const uint32_t e = (uint32_t)(v >> 32);
        if (e & 1) return;                         // being written
        const int ups = b.n*UT, all = ups + b.n*DOWNS;
        if (i >= all) { if (g_next.load(std::memory_order_acquire) == v) return; v = g_next.load(std::memory_order_acquire); continue; }
        if (!g_next.compare_exchange_weak(v, v + 1, std::memory_order_acq_rel)) continue;
        if (i < ups) { const int j = i/UT; do_up(b, j, i % UT); b.left_up[j].fetch_sub(1, std::memory_order_release); }
        else {
            const int j = (i - ups)/DOWNS;
            while (b.left_up[j].load(std::memory_order_acquire) > 0) pause_();
            do_down(b, j, (i - ups) % DOWNS);
        }
        volatile int *const done = b.done; const int value = b.value;
        if (g_left.fetch_sub(1, std::memory_order_acq_rel) == 1) { std::atomic_thread_fence(std::memory_order_release); *done = value; }
        v = g_next.load(std::memory_order_acquire);
    }
}
void helper() {
    uint32_t seen = 0;
    for (;;) {
        int idle = 0;
        while (g_epoch.load(std::memory_order_acquire) == seen) {
            pause_();
            if (++idle > 200000) {                 // a few ms: nobody is writing
                std::unique_lock<std::mutex> l(g_mu); g_asleep++;
                g_cv.wait(l, [&] { return g_epoch.load() != seen; }); g_asleep--; idle = 0;
            }
        }
        seen = g_epoch.load(std::memory_order_acquire);
        work();
    }
}
}  // namespace

int m5cpu_known(int ty) {
    if (!(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("bmi2") && __builtin_cpu_supports("f16c"))) return 0;
#define X(t) if (ty == t) return 1;
    TYPES(X)
#undef X
    return 0;
}
int m5cpu_start(int threads) {
    if (g_threads) return g_threads;
    const auto bytes = [](uint64_t g, uint32_t neg) { uint64_t v = 0; for (int i = 0; i < 8; ++i) { const int x = (int)((g >> 8*i) & 255); v |= (uint64_t)(uint8_t)(neg >> i & 1 ? -x : x) << 8*i; } return v; };
    for (int i = 0; i < 2048; ++i) {
        const uint32_t u = iq1s_grid_gpu[i];
        const uint64_t g = ((uint64_t)((u >> 1) & 0x78787878u) << 32) | ((u & 0x0F0F0F0Fu) << 3);         // 8*(0, 1, 2)
        for (int j = 0; j < 8; ++j) for (int m = 0; m < 2; ++m) {
            const uint64_t b = (uint64_t)(uint8_t)((int)((g >> 8*j) & 255) - (m ? 9 : 7)) << 8*j;
            if (!j) g_1s[m][i] = g_1m[m << 11 | i] = 0;
            g_1s[m][i] |= b; g_1m[m << 11 | i] |= b;
        }
    }
    for (uint32_t i = 0; i < 65536; ++i) {
        const auto all = [](uint32_t k) { return k | (uint32_t)(__builtin_popcount(k) & 1) << 7; };      // an even number of signs
        if (i < 32768) g_2xxs[i] = bytes(iq2xxs_grid[i & 255], all(i >> 8));
        g_2xs[i] = bytes(iq2xs_grid[i & 511], all(i >> 9));
    }
    g_threads = threads;
    for (int i = 0; i < threads; ++i) std::thread(helper).detach();
    return threads;
}
void m5cpu_go(const m5cpu_job *j, int n, int ut, int dt, const int8_t *q, const float *s, int K, float clamp, float *out, volatile int *done, int value) {
    m5cpu_wait();
    if (n > MAXJ) n = MAXJ;                        // the caller never asks for more: 4 tokens of at most 15 experts
    const uint32_t e = (uint32_t)(g_next.load() >> 32);
    g_next.store((uint64_t)(e + 1) << 32 | 0xFFFFFFFu, std::memory_order_release);
    batch &b = g_b;
    int T = 0;
    for (int i = 0; i < n; ++i) { b.j[i] = j[i]; for (int k = 0; k < j[i].cnt; ++k) if (j[i].pairs[k]/K >= T) T = j[i].pairs[k]/K + 1; b.left_up[i].store(UT, std::memory_order_relaxed); }
    b.n = n; b.ut = ut; b.dt = dt; b.q = q; b.s = s; b.K = K; b.clamp = clamp; b.out = out; b.done = done; b.value = value;
    for (int t = 0; t < T; ++t) for (int i = 0; i < LD; i += 32) _mm256_store_si256((__m256i *)(b.qa[t] + i), _mm256_abs_epi8(_mm256_loadu_si256((const __m256i *)(q + t*LD + i))));
    g_left.store(n*(UT + DOWNS), std::memory_order_relaxed);
    g_next.store((uint64_t)(e + 2) << 32, std::memory_order_release);
    g_epoch.fetch_add(1);
    if (g_asleep.load()) { std::lock_guard<std::mutex> l(g_mu); g_cv.notify_all(); }
}
void m5cpu_wait(void) {
    if (!g_b.done) return;
    if (g_left.load(std::memory_order_acquire) > 0) work();
    while (*g_b.done != g_b.value) pause_();       // written after the count: a late write must not cover the next one
    g_b.done = nullptr;
}
#pragma GCC pop_options
#else
int m5cpu_known(int) { return 0; }
int m5cpu_start(int) { return 0; }
void m5cpu_go(const m5cpu_job *, int, int, int, const int8_t *, const float *, int, float, float *, volatile int *, int) {}
void m5cpu_wait(void) {}
#endif
