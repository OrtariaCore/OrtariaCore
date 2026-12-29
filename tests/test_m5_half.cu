// Prompts: the BF16 matrices in halves (iq_half.cuh) against the older kernel, and the packed products by blocks of 64 rows (batch_deep) against
// those of 32 (batch), which must give the same bits; then the time of each.
#include "../cuda/mistral5/iq_half.cuh"
#include "../cuda/mistral5/iq.h"
#include "../cuda/mistral5/pack.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace m5iq;
#define CK(x) do { const cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
static uint32_t rnd() { static uint32_t s = 2463534242u; s ^= s << 13; s ^= s >> 17; return s ^= s << 5; }
static float gauss() { float a = 0; for (int i = 0; i < 6; ++i) a += (float)(rnd() & 0xFFFF)/65536.0f - 0.5f; return a*1.4f; }
static uint16_t small_half() { return (uint16_t)((15 - 8 + rnd()%3) << 10 | (rnd() & 1023)); }
template <class T> static T *dev(const std::vector<T> &v) { T *p; CK(cudaMalloc(&p, v.size()*sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice)); return p; }
static int big = 118;                                       // the exponent of the smallest BF16 weights
static std::vector<uint8_t> matrix(int ty, size_t rows, int cols) {      // random codes, sane scales
    const size_t bb = m5r_block_bytes(ty), n = rows*(cols/256); std::vector<uint8_t> raw(n*bb), rec(n*bb);
    for (size_t i = 0; i + 4 <= raw.size(); i += 4) { const uint32_t v = rnd(); memcpy(&raw[i], &v, 4); }
    for (size_t i = 0; i < n; ++i) {
        uint8_t *b = raw.data() + i*bb; const uint16_t h = small_half(), g = small_half();
        if (ty == M5R_Q8_0) for (int k = 0; k < 8; ++k) { const uint16_t v = small_half(); memcpy(b + 34*k, &v, 2); }
        else if (ty == M5R_BF16) for (int k = 0; k < 256; ++k) { const uint16_t v = (uint16_t)((rnd() & 1) << 15 | (big + rnd()%8) << 7 | (rnd() & 127)); memcpy(b + 2*k, &v, 2); }
        else if (ty == M5R_Q4_K || ty == M5R_Q5_K) { memcpy(b, &h, 2); memcpy(b + 2, &g, 2); }
        else memcpy(b + (ty == M5R_Q6_K ? 208 : 0), &h, 2);
    }
    m5r_pack_matrix(ty, raw.data(), rows, cols, rec.data());
    return rec;
}
static int failed;
static double gap(const std::vector<float> &a, const std::vector<float> &b, size_t row) {      // the worst column: norm of the difference over that of the result
    double worst = 0;
    for (size_t c = 0; c < a.size(); c += row) { double d = 0, n = 0; for (size_t i = c; i < c + row; ++i) { d += pow((double)a[i] - b[i], 2); n += pow((double)b[i], 2); } if (!(d <= 1e300)) return 1e9; if (n > 0) worst = fmax(worst, sqrt(d/n)); }
    return worst;
}
template <class F> static float timed(int n, F f) {
    cudaEvent_t a, b; float ms = 0; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); f(); f();
    CK(cudaEventRecord(a)); for (int i = 0; i < n; ++i) f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&ms, a, b)); cudaEventDestroy(a); cudaEventDestroy(b);
    return ms/n;
}
static std::vector<float> back(const float *p, size_t n) { std::vector<float> o(n); CK(cudaDeviceSynchronize()); CK(cudaGetLastError()); CK(cudaMemcpy(o.data(), p, n*4, cudaMemcpyDeviceToHost)); return o; }
static void verdict(const char *what, int ty, int rows, int cols, int T, double e, double limit, bool same, float a, float b) {
    const bool ok = e <= limit && same; failed += !ok;
    printf("%-6s type %2d %5d x %4d, %4d columns: gap %.1e%s, before %.3f ms, halves %.3f ms (x%.2f) %s\n", what, ty, rows, cols, T, e, same ? "" : " A COLUMN DEPENDS ON THE OTHERS", a, b, a/b, ok ? "ok" : "FAILED");
}
static void dense(int ty, int rows, int cols, int T, int n, int low = -10, int span = 21) {      // low, span: the powers of two of the columns
    std::vector<float> x((size_t)T*cols); for (int t = 0; t < T; ++t) { const float size = ldexpf(1.0f, (int)(rnd()%span) + low); for (int i = 0; i < cols; ++i) x[(size_t)t*cols + i] = size*gauss()*(i % 97 == 5 ? 20.0f : 1.0f); }
    uint8_t *w = dev(matrix(ty, rows, cols)); float *X = dev(x), *O; CK(cudaMalloc(&O, (size_t)T*rows*4));
    const m5iq_part p = {w, O, ty, rows};
    const auto go = [&](const float *in, int t) { if (!m5iq_dense(1, &p, in, t, cols, 0)) { printf("no kernel for type %d\n", ty); exit(1); } };
    m5iq_half(0); go(X, T); const auto a = back(O, (size_t)T*rows); const float ta = timed(n, [&] { go(X, T); });
    m5iq_half(1); CK(cudaMemset(O, 0xFF, (size_t)T*rows*4)); go(X, T); const auto b = back(O, (size_t)T*rows); const float tb = timed(n, [&] { go(X, T); });
    const int first = T/2/8*8 + 3, few = 17;                 // other neighbours, other width
    go(X + (size_t)first*cols, few); const auto c = back(O, (size_t)few*rows); m5iq_half(0);
    verdict("dense", ty, rows, cols, T, gap(b, a, rows), 1e-3, !memcmp(c.data(), &b[(size_t)first*rows], c.size()*4), ta, tb);
    cudaFree(w); cudaFree(X); cudaFree(O);
}
// NE experts of 512 x 2048 with SwiGLU, C columns each or so: the up matrices, then the down ones, written, then added to rows of tokens; blocks of 64 rows, of 32, 64 and 128 columns
template <int UT, int DT> static void experts(int NE, int C, int n) {
    enum { FF = 512, W = 2048 };
    std::vector<int> bounds(1, 0); for (int e = 0; e < NE; ++e) bounds.push_back(bounds.back() + (e % 5 == 3 ? 0 : C - 3 + (int)(rnd()%7)));
    const int T = bounds.back(), cols = (T + 7)/8*8, most = C + 3, toks = (T + 7)/8;
    std::vector<float> x((size_t)cols*W); for (auto &v : x) v = gauss();
    std::vector<int> dst(T); for (int i = 0; i < T; ++i) { const int k = (int)((i*37LL) % T); dst[i] = k/8*9 + k%8; }
    if (T % 37 == 0) for (int i = 0; i < T; ++i) dst[i] = i/8*9 + i%8;
    std::vector<float> weight((size_t)toks*8); for (auto &v : weight) v = (float)(rnd()%1000)/1000.0f;
    std::vector<uint8_t> m; std::vector<size_t> at; const size_t gb = (size_t)FF*(W/256)*m5r_block_bytes(UT), db = (size_t)W*(FF/256)*m5r_block_bytes(DT);
    { const auto u = matrix(UT, (size_t)2*FF*NE, W), d = matrix(DT, (size_t)W*NE, FF); m.resize(NE*(2*gb + db)); for (int e = 0; e < NE; ++e) { at.push_back(e*(2*gb + db)); memcpy(&m[at[e]], &u[e*2*gb], 2*gb); memcpy(&m[at[e] + 2*gb], &d[e*db], db); } }
    char *M = (char *)dev(m); std::vector<const char *> addr; for (size_t v : at) addr.push_back(M + v);
    const char **A = dev(addr); int *B = dev(bounds), *D = dev(dst); float *X = dev(x), *O, *G = dev(std::vector<float>(toks, 0.0f)), *V = dev(weight); long long *S; int8_t *q, *h; float2 *s, *hs;
    CK(cudaMalloc(&O, (size_t)(toks*9)*W*4)); CK(cudaMalloc(&S, (size_t)toks*W*8)); CK(cudaMalloc(&q, (size_t)cols*W)); CK(cudaMalloc(&s, (size_t)cols*W/4)); CK(cudaMalloc(&h, (size_t)cols*FF)); CK(cudaMalloc(&hs, (size_t)cols*FF/4));
    quantize_tiled<<<dim3((W/4 + 255)/256, cols), 256>>>(X, q, s, W);
    batch_args a = {}; a.addr = A; a.bounds = B; a.n = T; a.glu = gb; a.q = q; a.s = s; a.cols = W; a.rows = FF; a.out8 = h; a.outs = hs; a.across = 1;
    batch_args b = {}; b.addr = A; b.off = 2*gb; b.bounds = B; b.n = T; b.dst = D; b.q = h; b.s = hs; b.cols = FF; b.rows = W; b.out = O; b.weight = V; b.gate = G; b.across = 1;
    batch_args r = b; r.sum = S;
    const auto old = [&](const batch_args &z, auto up) { constexpr int UP = decltype(up)::value, TY = UP == 2 ? UT : DT; if (most <= 32) batch_go<TY, 1, UP>(z, NE, most + 7, 0); else batch_go<TY, 2, UP>(z, NE, most + 7, 0); };
    using U2 = std::integral_constant<int, 2>; using U0 = std::integral_constant<int, 0>; using Um = std::integral_constant<int, -1>;
    const float ta = timed(n, [&] { old(a, U2()); }), ts = timed(n, [&] { old(r, Um()); });
    {   // blocks of 64 rows
        const auto tall = [&](const batch_args &z, auto up, auto nt) { constexpr int UP = decltype(up)::value, NT = decltype(nt)::value, TY = UP == 2 ? UT : DT; batch_best<TY, NT, UP>(z, NE, most + 7, 0); };
        using N1 = std::integral_constant<int, 1>; using N2 = std::integral_constant<int, 2>; using N4 = std::integral_constant<int, 4>;
        const auto all = [&](std::vector<char> &out) {
            const size_t A0 = (size_t)cols*FF, A1 = A0/4, A2 = (size_t)(toks*9)*W*4, A3 = (size_t)toks*W*8; out.resize(A0 + A1 + A2 + A3);
            CK(cudaDeviceSynchronize()); CK(cudaGetLastError()); CK(cudaMemcpy(&out[0], h, A0, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&out[A0], hs, A1, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&out[A0 + A1], O, A2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&out[A0 + A1 + A2], S, A3, cudaMemcpyDeviceToHost)); };
        const auto wipe = [&] { CK(cudaMemset(h, 0, (size_t)cols*FF)); CK(cudaMemset(hs, 0, (size_t)cols*FF/4)); CK(cudaMemset(O, 0, (size_t)(toks*9)*W*4)); CK(cudaMemset(S, 0, (size_t)toks*W*8)); };
        std::vector<char> v[4]; float u[4], d[4]; m5iq_deep(0);
        wipe(); old(a, U2()); old(b, U0()); old(r, Um()); all(v[0]); m5iq_deep(1);
        const auto one = [&](int k, auto nt) { wipe(); tall(a, U2(), nt); tall(b, U0(), nt); tall(r, Um(), nt); all(v[k]); u[k] = timed(n, [&] { tall(a, U2(), nt); }); d[k] = timed(n, [&] { tall(r, Um(), nt); }); };
        one(1, N1()); one(2, N2()); one(3, N4()); m5iq_deep(0);
        const bool same = v[0] == v[1] && v[0] == v[2] && v[0] == v[3]; failed += !same;
        printf("deep   %d/%d, %d columns: swiglu %.3f ms, 64 rows by 32, 64, 128 columns %.3f %.3f %.3f; added %.3f ms, %.3f %.3f %.3f %s\n", UT, DT, T, ta, u[1], u[2], u[3], ts, d[1], d[2], d[3], same ? "same bits ok" : "FAILED");
    }
    for (void *p : {(void *)M, (void *)A, (void *)B, (void *)D, (void *)X, (void *)O, (void *)G, (void *)V, (void *)S, (void *)q, (void *)s, (void *)h, (void *)hs}) cudaFree(p);
}
// the hc matrix, 256 rows of 8192, in 4 parts: their sum, and the time
static void parts(int T) {
    enum { ROWS = 256, COLS = 8192 };
    std::vector<float> x((size_t)T*COLS); for (auto &v : x) v = gauss();
    uint8_t *w = dev(matrix(M5R_Q8_0, ROWS, COLS)); float *X = dev(x), *O, *P; CK(cudaMalloc(&O, (size_t)T*ROWS*4)); CK(cudaMalloc(&P, (size_t)T*ROWS*16));
    const m5iq_part one = {w, O, M5R_Q8_0, ROWS}, four = {w, P, M5R_Q8_0, ROWS}; m5iq_half(1);
    const auto a = [&] { if (!m5iq_dense(1, &one, X, T, COLS, 0)) exit(1); }; const auto b = [&] { if (!m5iq_parts(4, four, X, T, COLS, 0)) exit(1); };
    a(); b(); const auto oa = back(O, (size_t)T*ROWS), ob = back(P, (size_t)T*ROWS*4); std::vector<float> sum(oa.size());
    for (size_t i = 0; i < sum.size(); ++i) sum[i] = ob[i] + ob[sum.size() + i] + ob[2*sum.size() + i] + ob[3*sum.size() + i];
    const float ta = timed(20, a), tb = timed(20, b); verdict("parts", M5R_Q8_0, ROWS, COLS, T, gap(sum, oa, ROWS), 1e-5, true, ta, tb);
    cudaFree(w); cudaFree(X); cudaFree(O); cudaFree(P);
}
// Blocks of 64 rows (batch_deep) against those of 32: the same bits; the time by 64 columns, by 128
static void deep(int ty, int rows, int cols, int T, int n) {
    std::vector<float> x((size_t)T*cols); for (auto &v : x) v = gauss();
    uint8_t *w = dev(matrix(ty, rows, cols)); float *X = dev(x), *O; CK(cudaMalloc(&O, (size_t)T*rows*4)); const m5iq_part p = {w, O, ty, rows};
    const auto go = [&] { if (!m5iq_dense(1, &p, X, T, cols, 0)) exit(1); };
    std::vector<float> r[4]; float t[4]; m5iq_half(0);
    for (int k = 0; k < 4; ++k) { m5iq_deep(k & 1); m5iq_wide(k & 2 ? 64 : 0); CK(cudaMemset(O, 0xFF, (size_t)T*rows*4)); go(); r[k] = back(O, (size_t)T*rows); t[k] = timed(n, go); }
    m5iq_wide(0); m5iq_deep(0);
    bool same = true; for (int k = 1; k < 4; ++k) same = same && !memcmp(r[0].data(), r[k].data(), r[0].size()*4);
    failed += !same; printf("deep   type %2d %5d x %4d, %4d columns: 64 columns %.3f ms, 64 rows too %.3f ms (x%.2f), 128 columns %.3f and %.3f ms %s\n", ty, rows, cols, T, t[0], t[1], t[0]/t[1], t[2], t[3], same ? "same bits ok" : "FAILED");
    cudaFree(w); cudaFree(X); cudaFree(O);
}
int main() {
    size_t b; if (!m5iq_reserve(2048, 8192, &b)) return 1;
    m5iq_across(1); m5iq_deep(0);
    for (int t : {M5R_Q8_0, M5R_IQ4_XS, M5R_Q3_K, M5R_Q4_K, M5R_Q5_K, M5R_Q6_K, M5R_IQ3_S, M5R_IQ2_S, M5R_IQ2_XS, M5R_IQ2_XXS, M5R_IQ3_XXS, M5R_IQ1_S, M5R_IQ1_M}) deep(t, 512, 1024, 717, 5);
    deep(M5R_Q5_K, 8192, 2048, 2048, 10); deep(M5R_Q5_K, 4096, 2048, 2048, 10); deep(M5R_Q5_K, 2048, 2048, 2048, 10); deep(M5R_IQ4_XS, 2048, 8192, 1024, 10); deep(M5R_Q8_0, 8192, 256, 2048, 10); deep(M5R_Q8_0, 256, 8192, 2048, 10); deep(M5R_Q8_0, 256, 1024, 2048, 10); deep(M5R_Q5_K, 2048, 2048, 512, 10); deep(M5R_Q8_0, 256, 1024, 512, 10); deep(M5R_Q8_0, 64, 2048, 512, 10); deep(M5R_Q8_0, 8192, 256, 512, 10);
    experts<M5R_Q8_0, M5R_Q8_0>(1, 1800, 5); experts<M5R_IQ1_M, M5R_IQ2_XS>(20, 60, 5);
    dense(M5R_BF16, 96, 1024, 150, 5);                      // a last tile of 32 rows
    big = 129; dense(M5R_BF16, 64, 2048, 512, 2, -132, 5); dense(M5R_BF16, 64, 2048, 512, 2); big = 118;      // weights up to 1023; with them, columns whose largest value is near the smallest floats
    dense(M5R_BF16, 64, 2048, 512, 2, 119, 3);              // columns whose largest value is near the end of the floats
    dense(M5R_BF16, 2048, 2048, 2048, 10); dense(M5R_BF16, 512, 2048, 512, 10); dense(M5R_BF16, 64, 2048, 512, 10); dense(M5R_BF16, 1024, 2048, 512, 10);
    parts(512); parts(384); parts(20);
    experts<M5R_IQ3_S, M5R_IQ3_S>(48, 16, 5); experts<M5R_IQ3_S, M5R_IQ3_S>(48, 60, 5); experts<M5R_IQ2_S, M5R_IQ3_XXS>(48, 250, 5); experts<M5R_IQ3_S, M5R_IQ3_S>(48, 250, 5);
    printf(failed ? "%d FAILED\n" : "all good\n", failed);
    return failed != 0;
}
