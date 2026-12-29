// The packed kernels of Radeon cards on the processor (tests/test_amd_kernels.py compiles this for each generation, and with faults).
//   unpack   every weight, read by the text of the kernels, is the one of ggml: equal, not close
//   experts  a decoded pass by blocks of 2, 4 and 8 waves: the same bits, and near the product in double precision
//   attention  the attention of a prompt and the scores of the indexer with the matrix instructions: near double precision
//   floats   a matrix in BF16 for a prompt: two kernels, the same bits
//   nemo_experts, nemo_keys, nemo_attention   NemoChonk: the late experts after the others, the same keys as in FP32, its attention
//   products   the products that take the place of rocBLAS on gfx1031 and gfx1032: near double precision, nothing written beside them
//   prompt   the products by columns, with sdot4 or with the matrix instructions: near the product in double precision
// Nothing here says that a card does the same.  Prints a sum of the results, to compare the generations.
#include "cuda/qwen4/qx.cuh"
#include "cuda/mistral5/iq_half.cuh"
namespace qx {
#include "rocm/qx_amd.cuh"
}
#include "rocm/ds4_amd_products.cuh"
#include "tests/amd_experts.h"
#include "tests/amd_attention.h"
int m5iq_deep_from() { return 0; }
// One activation of 1 and the others 0: the product is the weight.
template <int TY> static void unpack(const char *name) {
    enum { TILES = 32 };
    room<uint8_t> rec((size_t)TILES*32*m5r_block_bytes(TY)); const matrix m(TY, TILES*32, 256, rec.p);
    room<int8_t> q(256); room<float2> s(8); room<uint8_t> lut(tr<TY>::LUT + 16);
    for (int i = 0; i < 256; ++i) fill<TY>(lut.p, i, 256);
    size_t bad = 0; double worst = 0; const cols_t c[1] = {{q.p, s.p}};
    for (int t = 0; t < TILES; ++t) for (int lane = 0; lane < 32; ++lane) {
        rec_t<TY> kept; fetch<TY>(kept, (const char *)rec.p + (size_t)t*32*m5r_block_bytes(TY), lane);
        for (int i = 0; i < 256; ++i) {
            q[i] = 1; s[i/32] = {1.0f, 1.0f};
            float a[1] = {0.0f}; rec_t<TY> R = kept; mul<TY, 1>(a, R, c, 0, lut.p);
            q[i] = 0; s[i/32] = {0.0f, 0.0f};
            const float want = m.y[(size_t)(t*32 + lane)*256 + i];
            bad += a[0] != want; worst = worst_of(worst, fabs(a[0] - want)/fmaxf(fabsf(want), 1e-3f));
        }
    }
    // the offset of Q4_K is taken away in one rounding here and in two in ggml
    if (TY == M5R_Q4_K) verdict(worst < 1e-4, std::string("unpack ") + name + ": largest difference", worst);
    else verdict(!bad, std::string("unpack ") + name + ": weights that differ, of " + std::to_string(TILES*32*256), (double)bad);
}

static void grid(dim3 g, int threads, const std::function<void()> &f) { for (unsigned z = 0; z < g.z; ++z) for (unsigned y = 0; y < g.y; ++y) for (unsigned x = 0; x < g.x; ++x) shim_launch(1, threads, [&] { blockIdx = dim3(x, y, z); f(); }); }
template <int TY, int NW> static void pass(const xjobs &v, const int8_t *q, const float2 *s, room<int8_t> &h, room<float2> &hs, room<float> &out) {
    // one token at a time, then up to 4 together: the same bits
    grid(dim3(QX_FF/32, v.n), NW*32, [&] { glu_amd<TY, 4, true, NW>(v, nullptr, 1, q, s, h.p, hs.p); });
    grid(dim3(QX_WIDTH/(16*NW), v.n), NW*32, [&] { down_amd<TY, 4, true, NW>(v, nullptr, 1, 2*(int64_t)glu_bytes(TY), h.p, hs.p, out.p); });
}
template <int TY> static void experts(const char *name) {
    enum { T = 4, PAIRS = T*QX_SLOTS };
    static expert sh(M5R_Q8_0); const expert a(TY), b(TY);
    std::vector<float> x((size_t)T*QX_WIDTH); for (auto &f : x) f = ((int)(rnd() % 2001) - 1000)*2e-4f;
    room<int8_t> q(x.size()); room<float2> s(x.size()/32); to8(x.data(), q.p, s.p, x.size());
    xjobs v = {}; v.n = 3; const int col[] = {8, 17, 26, 35, 0, 9, 27, 21}; memcpy(v.col, col, sizeof col);
    v.j[0] = {(const char *)sh.w.p, 4, 0}; v.j[1] = {(const char *)a.w.p, 3, 4}; v.j[2] = {(const char *)b.w.p, 1, 7};
    room<int8_t> h[3] = {room<int8_t>(PAIRS*QX_FF), room<int8_t>(PAIRS*QX_FF), room<int8_t>(PAIRS*QX_FF)};
    room<float2> hs[3] = {room<float2>(PAIRS*QX_FF/32), room<float2>(PAIRS*QX_FF/32), room<float2>(PAIRS*QX_FF/32)};
    room<float> o[3] = {room<float>(PAIRS*QX_WIDTH), room<float>(PAIRS*QX_WIDTH), room<float>(PAIRS*QX_WIDTH)};
    pass<TY, 2>(v, q.p, s.p, h[0], hs[0], o[0]); pass<TY, 4>(v, q.p, s.p, h[1], hs[1], o[1]); pass<TY, 8>(v, q.p, s.p, h[2], hs[2], o[2]);
    bool same = true; double steps = 0, err = 0;
    for (int k = 1; k < 3; ++k) same = same && !memcmp(h[0].p, h[k].p, h[0].n) && !memcmp(hs[0].p, hs[k].p, hs[0].n*8) && !memcmp(o[0].p, o[k].p, o[0].n*4);
    // alone: the expert of three tokens, one by one
    room<int8_t> h1(PAIRS*QX_FF); room<float2> s1(PAIRS*QX_FF/32); room<float> o1(PAIRS*QX_WIDTH);
    for (int k = 0; k < 8; ++k) { xjobs w = {}; w.n = 2; w.j[0] = {(const char *)sh.w.p, 0, 0}; w.j[1] = v.j[k < 4 ? 0 : k < 7 ? 1 : 2]; w.j[1].cnt = 1; w.j[1].first = 0; w.col[0] = col[k];
        if (k < 4) { w.n = 1; w.j[0] = w.j[1]; } pass<TY, 4>(w, q.p, s.p, h1, s1, o1); }
    const bool alone = !memcmp(o1.p, o[0].p, o1.n*4) && !memcmp(h1.p, h[0].p, h1.n);
    for (int k = 0; k < 8; ++k) { const int p = col[k], t = p/QX_SLOTS; compare(k < 4 ? sh : k < 7 ? a : b, q.p + t*QX_WIDTH, s.p + t*QX_WIDTH/32, [&](int r) { return h[0][p*QX_FF + r]; }, [&](int r) { return hs[0][(p*QX_FF + r)/32].x; }, o[0].p + p*QX_WIDTH, steps, err); }
    add(o[0].p, o[0].n*4);
    verdict(same, std::string("experts ") + name + ": blocks of 64, 128, 256 agree", same); verdict(alone, std::string("experts ") + name + ": alone or together", alone);
    verdict(steps < 0.51, std::string("experts ") + name + ": gated, steps of int8", steps); verdict(err < 2e-6, std::string("experts ") + name + ": down, relative error", err);
}

template <int TY, int DT, int NT> static void prompt(const char *name) {
    enum { N = 45, NE = 2 };
    const expert a(TY, DT), b(TY, DT); const char *const at[NE] = {(const char *)a.w.p, (const char *)b.w.p}; const int bounds[NE + 1] = {0, 34, N};
    std::vector<float> x((size_t)N*QX_WIDTH); for (auto &f : x) f = ((int)(rnd() % 2001) - 1000)*2e-4f;
    room<int8_t> q(x.size()); room<float2> s(x.size()/32); to8(x.data(), q.p, s.p, x.size());
    room<int8_t> tq((size_t)48*QX_WIDTH), h((size_t)48*QX_FF); room<float2> ts((size_t)48*QX_WIDTH/32), hs((size_t)48*QX_FF/32); room<float> o((size_t)N*QX_WIDTH);
    for (int c = 0; c < N; ++c) { for (int w = 0; w < QX_WIDTH/4; ++w) memcpy(tq.p + 4*tiled_word(c, w, QX_WIDTH), q.p + (size_t)c*QX_WIDTH + 4*w, 4); for (int k = 0; k < QX_WIDTH/32; ++k) ts[tiled_scale(c, k, QX_WIDTH)] = s[(size_t)c*(QX_WIDTH/32) + k]; }
    batch_args u = {}; u.addr = at; u.bounds = bounds; u.n = N; u.glu = expert::bytes(TY); u.q = tq.p; u.s = ts.p; u.cols = QX_WIDTH; u.rows = QX_FF; u.out8 = h.p; u.outs = hs.p;
    batch_args d = {}; d.addr = at; d.off = 2*expert::bytes(TY); d.bounds = bounds; d.n = N; d.q = h.p; d.s = hs.p; d.cols = QX_FF; d.rows = QX_WIDTH; d.out = o.p;
    const int groups = (40 + NT*32 - 1)/(NT*32);
    grid(dim3(QX_FF/32, NE, groups), 256, [&] { batch<TY, NT, 2>(u); });
    d.across = 1; grid(dim3(groups, NE, QX_WIDTH/32), 256, [&] { batch<DT, NT, 0>(d); });
    double steps = 0, err = 0;
    for (int c = 0; c < N; c += c == 33 ? 1 : 11) compare(c < 34 ? a : b, q.p + (size_t)c*QX_WIDTH, s.p + (size_t)c*QX_WIDTH/32, [&](int r) { return h[tiled_word(c, r >> 2, QX_FF)*4 + (r & 3)]; }, [&](int r) { return hs[tiled_scale(c, r >> 5, QX_FF)].x; }, o.p + (size_t)c*QX_WIDTH, steps, err);
    add(o.p, o.n*4);
    const std::string w = std::string("prompt ") + name + " by " + std::to_string(NT*32);
    verdict(steps < 0.51, w + ": gated, steps of int8", steps); verdict(err < 2e-6, w + ": down, relative error", err);
}

// a matrix in BF16 and a prompt: the kernel that keeps the rows in the memory of the block gives the bits of the one that reads them again
static void floats(int R, int C, int N) {
    room<uint8_t> rec((size_t)R*C*2); const matrix m(M5R_BF16, R, C, rec.p); room<float> x((size_t)N*C), o((size_t)N*R), k((size_t)N*R);
    for (size_t i = 0; i < x.n; ++i) x[i] = ((int)(rnd() % 2001) - 1000)*2e-3f;
    dense_args a = {}; a.T = N; a.cols = C; a.nrec = C/256; a.np = 1; a.p[0].w = (const char *)rec.p; a.p[0].x = x.p; a.p[0].rows = R; a.p[0].type = M5R_BF16;
    a.p[0].out = o.p; grid(dim3((R + 31)/32, (N + 7)/8), 32*a.nrec, [&] { batch_bf16(a); });
    a.p[0].out = k.p; grid(dim3((R + IQ_BF_ROWS - 1)/IQ_BF_ROWS, (N + IQ_BF_COLS - 1)/IQ_BF_COLS), 32*a.nrec, [&] { batch_bf16_kept(a); });
    double top = 0, far = 0;
    for (int c = 0; c < N; ++c) for (int r = 0; r < R; ++r) { double v = 0; for (int i = 0; i < C; ++i) v += (double)m.y[(size_t)r*C + i]*x[(size_t)c*C + i]; top = fmax(top, fabs(v)); far = worst_of(far, fabs(v - o[(size_t)c*R + r])); }
    const std::string what = "BF16, " + std::to_string(R) + " x " + std::to_string(C) + ", " + std::to_string(N) + " tokens";
    verdict(far/top < 1e-6, what + ": relative error", far/top); verdict(!memcmp(o.p, k.p, o.n*4), "  rows kept: the same bits", !memcmp(o.p, k.p, o.n*4)); add(k.p, k.n*4);
}
#if DS4_AMD_TILES
template <int NT> static void dense() {
    enum { R = 96, C = 512, N = 45 };
    room<uint8_t> rec((size_t)R*C*2); const matrix m(M5R_BF16, R, C, rec.p); room<float> x((size_t)N*C), o((size_t)N*R);
    for (size_t i = 0; i < x.n; ++i) x[i] = ((int)(rnd() % 2001) - 1000)*2e-3f;
    room<int8_t> q(x.n); room<float2> s(x.n/32), ts((size_t)48*C/32); to8(x.p, q.p, s.p, x.n);
    for (int c = 0; c < N; ++c) for (int k = 0; k < C/32; ++k) ts[tiled_scale(c, k, C)] = s[(size_t)c*(C/32) + k];
    batch_args a = {}; a.w = (const char *)rec.p; a.n = N; a.cols = C; a.rows = R; a.s = ts.p; a.out = o.p;
    grid(dim3((R + 63)/64, 1, (N + NT*32 - 1)/(NT*32)), 256, [&] { halves<NT>(a, x.p); });
    double top = 0, far = 0;
    for (int c = 0; c < N; ++c) for (int r = 0; r < R; ++r) { double v = 0; for (int i = 0; i < C; ++i) v += (double)m.y[(size_t)r*C + i]*x[(size_t)c*C + i]; top = fmax(top, fabs(v)); far = worst_of(far, fabs(v - o[(size_t)c*R + r])); }
    verdict(far/top < 1e-3, "dense BF16 in halves by " + std::to_string(NT*32) + ": relative error", far/top);
}
template <bool LOW> static void attention(unsigned T, unsigned H, unsigned Hkv, unsigned pos0, bool sparse) {
    const attention_case c(T, H, Hkv, pos0, sparse); room<uint8_t> k(c.k.size()), v(c.v.size()); memcpy(k.p, c.k.data(), k.n); memcpy(v.p, c.v.data(), v.n); std::vector<float> o(c.want.size(), 1e9f);
    grid(dim3(Hkv, c.pairs), 256, [&] { qwen4_cuda::attention_tiles<LOW>(o.data(), c.q.data(), c.gate.data(), (const __half *)k.p, (const __half *)v.p, sparse ? c.list.data() : nullptr, sparse ? c.counts.data() : nullptr, H, Hkv, T, pos0, c.stride, sparse, c.scale); });
    const double far = c.far(o.data()); verdict(far < (LOW ? 5e-6 : 2e-3), c.name(LOW), far); add(o.data(), o.size()*4);
}
static void index(unsigned T, unsigned N, unsigned H, unsigned pos0, unsigned ratio, unsigned across) {
    const index_case c(T, N, H, pos0, ratio); room<uint16_t> k(c.k.size()); memcpy(k.p, c.k.data(), k.n*2); std::vector<float> o(c.want.size(), 1e9f); gridDim = dim3(across, (T + 15)/16);
    grid(dim3(across, (T + 15)/16), 128, [&] { qwen4_cuda::idx_score_tiles(o.data(), c.q.data(), (const __half *)k.p, T, N, H, pos0, ratio); });
    const double far = c.far(o.data()); verdict(far < 5e-6, "scores of the indexer, " + std::to_string(T) + " tokens, " + std::to_string(N) + " blocks, " + std::to_string(H) + " heads", far);
}
#endif

#include "tests/amd_nemo.h"
// every way ds4_rocm.cu asks for a product: transposed or not, FP32, FP16 or BF16, rows of the result apart, several at once, added to what is there
template <class In, class Out> static void products(const char *name) {
    using namespace ds4_products;
    struct shape { int m, n, k, count; bool ta, tb; float alpha, beta; };
    static const shape shapes[] = {{130, 70, 77, 1, true, false, 1, 0}, {64, 64, 32, 1, true, false, 1, 1}, {1, 1, 300, 2, true, false, 1, 0}, {5, 129, 33, 3, false, false, 0.5f, 0},
                                   {67, 3, 1, 1, false, false, 1, 1}, {31, 66, 65, 2, true, true, -2, 0.25f}, {66, 31, 40, 1, false, true, 1, 0}, {8, 8, 0, 1, true, false, 1, 0}, {8, 8, 0, 1, true, false, 1, 1}};
    double far = 0; bool clean = true; int refused = 0;
    for (const shape &z : shapes) {
        const int ra = z.ta ? z.m : z.k, ca = z.ta ? z.k : z.m, rb = z.tb ? z.k : z.n, cb = z.tb ? z.n : z.k;      // runs of a matrix, and their length
        const int lda = std::max(ca, 1) + 3, ldb = std::max(cb, 1) + 5, ldc = z.m + 2;
        const size_t na = (size_t)std::max(ra, 1)*lda + 7, nb = (size_t)std::max(rb, 1)*ldb + 1, nc = (size_t)z.n*ldc + 9;
        room<In> a(na*z.count), b(nb*z.count); room<Out> c(nc*z.count);
        std::vector<float> fa(a.n), fb(b.n); std::vector<double> was(c.n);
        const auto drawn = [](float *f, auto &to) { const float v = ((int)(rnd() % 255) - 127)/128.0f;       // the same number in the three formats
            if constexpr (std::is_same_v<std::decay_t<decltype(to)>, bf16>) { uint32_t u; memcpy(&u, &v, 4); to.bits = u >> 16; } else put(to, v);
            *f = value(to); };
        for (size_t i = 0; i < a.n; ++i) drawn(&fa[i], a[i]);
        for (size_t i = 0; i < b.n; ++i) drawn(&fb[i], b[i]);
        for (size_t i = 0; i < c.n; ++i) { put(c[i], z.beta == 0 ? NAN : (float)(i % 13) - 6); was[i] = value(c[i]); }
        ds4_products::job g; if (!describe(g, z.ta, z.tb, z.m, z.n, z.k, z.alpha, a.p, lda, na, b.p, ldb, nb, z.beta, c.p, ldc, nc)) { clean = false; continue; }
        grid(ds4_products::blocks(g, z.count), LANES, [&] { product<In, Out>(g); });
        for (int t = 0; t < z.count; ++t) for (size_t at = 0; at < nc; ++at) {
            const size_t col = at/ldc, row = at%ldc; const double got = value(c[t*nc + at]);
            if (col >= (size_t)z.n || row >= (size_t)z.m) { const double w = was[t*nc + at]; clean = clean && (z.beta == 0 ? std::isnan(got) : got == w); continue; }
            double v = 0; for (int l = 0; l < z.k; ++l) v += (double)fa[t*na + (z.ta ? row*lda + l : l*(size_t)lda + row)]*fb[t*nb + (z.tb ? l*(size_t)ldb + col : col*ldb + l)];
            v = z.alpha*v + (z.beta == 0 ? 0 : z.beta*was[t*nc + at]);
            const double d = fabs(got - v)/8; far = d <= far ? far : std::isnan(d) ? 1e9 : d;
        }
        add(c.p, c.n*sizeof(Out));
        refused += !describe(g, z.ta, z.tb, z.m, z.n, z.k, 1, a.p, std::max(ca, 1) - 1, na, b.p, ldb, nb, 1, c.p, ldc, nc) + !describe(g, z.ta, z.tb, z.m, z.n, z.k, 1, a.p, lda, na, b.p, ldb, nb, 1, c.p, z.m - 1, nc);
    }
    const std::string w = std::string("products ") + name;
    verdict(far < (sizeof(Out) == 2 ? 1.5e-3 : 1e-6), w + ": largest error, for sums up to 8", far); verdict(clean, "  nothing written beside the result", clean); verdict(refused == 18, "  sizes that BLAS refuses", refused);
}

int main(int argc, char **argv) {
    ggml_init({1 << 20, nullptr, false});
    const std::string what = argc > 1 ? argv[1] : "all"; const bool all = what == "all";
    if (all || what == "unpack") { unpack<M5R_IQ2_XXS>("IQ2_XXS"); unpack<M5R_IQ2_S>("IQ2_S"); unpack<M5R_IQ3_XXS>("IQ3_XXS"); }
    if (all || what == "others") { unpack<M5R_IQ2_XS>("IQ2_XS"); unpack<M5R_IQ3_S>("IQ3_S"); unpack<M5R_IQ1_M>("IQ1_M"); unpack<M5R_Q8_0>("Q8_0"); unpack<M5R_Q4_K>("Q4_K"); }
    if (all || what == "experts") { experts<M5R_IQ3_XXS>("IQ3_XXS"); experts<M5R_IQ2_XXS>("IQ2_XXS"); experts<M5R_IQ2_S>("IQ2_S"); }
    if (all || what == "prompt") { prompt<M5R_IQ3_XXS, M5R_IQ2_S, 1>("IQ3_XXS/IQ2_S"); prompt<M5R_IQ2_XXS, M5R_IQ3_XXS, 2>("IQ2_XXS/IQ3_XXS"); prompt<M5R_IQ2_S, M5R_Q8_0, 4>("IQ2_S/Q8_0"); }
    if (all || what == "floats") { floats(96, 3072, 70); floats(64, 512, 64); floats(32, 768, 9); }
    if (all || what == "products") { using ds4_products::bf16; products<float, float>("FP32"); products<__half, float>("FP16"); products<bf16, float>("BF16"); products<__half, __half>("FP16 to FP16"); }
    if (all || what == "nemo_experts") { nemo_experts<M5R_IQ2_S, 1>("IQ2_S"); nemo_experts<M5R_IQ2_XXS, 2>("IQ2_XXS"); nemo_experts<M5R_IQ2_S, 4>("IQ2_S"); nemo_experts<M5R_IQ2_XXS, 4>("IQ2_XXS"); }
    if (all || what == "nemo_keys") { nemo_keys(40, 9000, 2048, false); nemo_keys(35, 700, 720, false); nemo_keys(2, 21000, 2048, true); }
#if DS4_AMD_TILES
    if (all || what == "nemo_attention") { nemo_attention<uint8_t>("e4m3", 4, 1500, 512, 1e-4f); nemo_attention<int8_t>("int8", 4, 70, 2048, 2e-4f); nemo_attention<__half>("halves", 3, 1100, 2048, 1); nemo_attention<float>("floats", 1, 0, 2048, 1); nemo_attention<float>("floats", 2, 600, 300, 1); }
    if (all || what == "dense") { dense<1>(); dense<2>(); dense<4>(); }
    if (all || what == "attention") { attention<true>(5, 16, 2, 60, false); attention<true>(4, 16, 2, 61, true); attention<true>(2, 8, 2, 0, false); attention<false>(3, 16, 2, 40, true); index(19, 150, 4, 500, 4, 2); index(33, 20, 3, 40, 4, 1); }
#endif
    printf("sum %016llx\n", (unsigned long long)sum);
    puts(failed ? "FAILED" : "all good");
    return failed != 0;
}
