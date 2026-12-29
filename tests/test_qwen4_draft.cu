// The DFlash2 draft on the card against a plain float version of its layers, the best of a row against a sort, and the
// packed products of 5 to 8 rows against those of a single one.  test_qwen4_draft <model.safetensors> [--host]
// The plain version computes with what the card has: weights in 4 or 8 bits, inputs of every product in 8 bits by 32
// values, keys and values in halves, everything else in float.  How far that is from the original is a line of its own.
// --host stops after what needs no card, on the same data: the weights, the states and the proposals they give.
#include "../cuda/mistral5/iq.h"
#include "../cuda/mistral5/pack.h"
#include "../cuda/qwen4/draft.h"
#include "../cuda/qwen4/quant.h"
#include <cuda_fp16.h>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
#define CK(x) do { const cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
typedef std::vector<float> vec;
static int failed, fd; static uint64_t data; static std::string head;
static void verdict(bool good, const char *what, double v) { printf("%-44s %.3g %s\n", what, v, good ? "ok" : "FAILED"); failed += !good; }
static float *dev(const vec &v) { float *p; CK(cudaMalloc(&p, v.size()*4)); CK(cudaMemcpy(p, v.data(), v.size()*4, cudaMemcpyHostToDevice)); return p; }
static vec host(const float *p, size_t n) { vec v(n); CK(cudaMemcpy(v.data(), p, n*4, cudaMemcpyDeviceToHost)); return v; }
static vec get(const std::string &name) {
    const size_t i = head.find("\"" + name + "\""), o = head.find("data_offsets", i); unsigned long long a, b;
    if (i == std::string::npos || sscanf(head.c_str() + head.find('[', o) + 1, "%llu ,%llu", &a, &b) != 2) { printf("no %s\n", name.c_str()); exit(1); }
    std::vector<uint16_t> r((b - a)/2); if (pread(fd, r.data(), b - a, (off_t)(data + a)) != (ssize_t)(b - a)) exit(1);
    vec v(r.size()); for (size_t k = 0; k < r.size(); ++k) { const uint32_t u = (uint32_t)r[k] << 16; memcpy(&v[k], &u, 4); } return v;
}
static bool eight, four;                                              // DS4_QWEN4_DRAFT_Q8, DS4_QWEN4_DRAFT_Q4
static void spread(size_t n, const std::function<void(size_t)> &f) { std::vector<std::thread> t; for (size_t k = 0; k < 12; ++k) t.emplace_back([&, k] { for (size_t i = k; i < n; i += 12) f(i); }); for (auto &q : t) q.join(); }
static float halved(float x) { return __half2float(__float2half(x)); }
static void through8(float *x, bool halves = true) { float m = 0; for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(x[i])); const float d = m/127.0f, id = d > 0 ? 1.0f/d : 0.0f, h = halves ? halved(d) : d; for (int i = 0; i < 32; ++i) x[i] = h*std::lround(x[i]*id); }      // weights, as draft.cu writes them
static vec inputs(vec x) {                                             // of a product, as the kernel `quantize`
    spread(x.size()/32, [&](size_t i) { float *const v = &x[i*32], m = 0; for (int k = 0; k < 32; ++k) m = std::max(m, std::fabs(v[k])); const float d = m*(1.0f/127.0f), r = m > 0 ? 127.0f/m : 0.0f; for (int k = 0; k < 32; ++k) v[k] = d*std::nearbyint(v[k]*r); }); return x;
}
static vec small(const std::string &name, bool original) { vec w = get(name); if (!original) spread(w.size()/32, [&](size_t i) { through8(&w[i*32]); }); return w; }
static vec big(const std::string &name, bool original) {              // a matrix as the card has it
    if (original || eight || (!four && name.find("mlp") == std::string::npos)) return small(name, original);
    vec w = get(name);
    spread(w.size()/256, [&](size_t i) { uint8_t b[144]; q4::block(&w[i*256], b); q4::unblock(b, &w[i*256]); }); return w;
}
static vec book(const std::string &name) { vec w = get(name); if (eight) spread(w.size()/32, [&](size_t i) { through8(&w[i*32], false); }); else spread(w.size()/256, [&](size_t i) { uint8_t b[q4::CODE]; q4::code(&w[i*256], b); q4::uncode(b, &w[i*256]); }); return w; }
static double apart(const vec &a, const vec &b) { double e = 0, s = 0; for (size_t i = 0; i < a.size(); ++i) { e += (double)(a[i] - b[i])*(a[i] - b[i]); s += (double)b[i]*b[i]; } return sqrt(e/s); }
static vec mul(const vec &w, const vec &x, int cols) {                 // rows of x times w[rows][cols]
    const int T = (int)(x.size()/cols), R = (int)(w.size()/cols); vec y((size_t)T*R); std::vector<std::thread> t;
    for (int k = 0; k < 12; ++k) t.emplace_back([&, k] { for (int r = k; r < R; r += 12) for (int i = 0; i < T; ++i) { double s = 0; for (int c = 0; c < cols; ++c) s += (double)w[(size_t)r*cols + c]*x[(size_t)i*cols + c]; y[(size_t)i*R + r] = (float)s; } });
    for (auto &q : t) q.join(); return y;
}
static vec product(const vec &w, const vec &x, int cols, bool original) { return mul(w, original ? x : inputs(x), cols); }
static vec norm(const vec &x, const vec &g) { const size_t n = g.size(); vec y(x.size()); for (size_t i = 0; i < x.size(); i += n) { double s = 0; for (size_t c = 0; c < n; ++c) s += (double)x[i + c]*x[i + c]; const double k = 1/sqrt(s/n + 1e-6); for (size_t c = 0; c < n; ++c) y[i + c] = (float)(x[i + c]*k*g[c]); } return y; }
static void rope(vec &x, int heads, const std::function<int(int)> &pos) {
    for (size_t r = 0; r < x.size()/(heads*128); ++r) for (int h = 0; h < heads; ++h) for (int i = 0; i < 64; ++i) {
        const double a = pos((int)r)*pow(1e7, -i/64.0), c = cos(a), s = sin(a); float *p = &x[(r*heads + h)*128 + i]; const double u = p[0], v = p[64]; p[0] = (float)(u*c - v*s); p[64] = (float)(v*c + u*s); }
}
static vec conv(const vec &x, const vec &dyn, int half, const vec &base) {
    vec y(x.size()); for (int b = 0; b < 8; ++b) for (int c = 0; c < 2048; ++c) for (int o = 0; o < 2 && b - o >= 0; ++o) y[b*2048 + c] += (base[(half*2 + o)*2048 + c] + dyn[b*512 + half*256 + o*128 + c/16])*x[(b - o)*2048 + c]; return y;
}
static double cosine(const float *a, const float *b, size_t n) { double x = 0, y = 0, z = 0; for (size_t i = 0; i < n; ++i) { x += (double)a[i]*b[i]; y += (double)a[i]*a[i]; z += (double)b[i]*b[i]; } return x/sqrt(y*z); }

static void rows(std::mt19937 &g, bool only_host) {                    // T rows together: the bits of each alone.  only_host: draws the same numbers, no more
    std::normal_distribution<float> N;
    for (int cols : {512, 2048, 6144, 8192}) {
        const int R = 256; const size_t n = (size_t)R*cols/32; std::vector<uint8_t> raw(n*34), rec(n*34);
        for (size_t i = 0; i < n; ++i) { const uint16_t h = (uint16_t)(9 << 10 | (g() & 1023)); memcpy(&raw[i*34], &h, 2); for (int k = 0; k < 32; ++k) raw[i*34 + 2 + k] = (uint8_t)g(); }
        m5r_pack_matrix(M5R_Q8_0, raw.data(), R, cols, rec.data());
        if (only_host) { for (int i = 0; i < 8*cols; ++i) (void)N(g); continue; }
        char *w; CK(cudaMalloc(&w, rec.size())); CK(cudaMemcpy(w, rec.data(), rec.size(), cudaMemcpyHostToDevice));
        vec x((size_t)8*cols); for (auto &v : x) v = N(g);
        float *X = dev(x), *Y = dev(vec((size_t)8*R)); vec one;
        const auto run = [&](const float *in, int T) { m5iq_part p = {}; p.w = w; p.out = Y; p.type = M5R_Q8_0; p.rows = R; if (!m5iq_dense_rows(1, &p, in, T, cols, 0)) { printf("no kernel\n"); exit(1); } return host(Y, (size_t)T*R); };
        for (int t = 0; t < 8; ++t) { const vec y = run(X + (size_t)t*cols, 1); one.insert(one.end(), y.begin(), y.end()); }
        int differ = 0; for (int T = 2; T <= 8; ++T) { const vec y = run(X, T); differ += memcmp(y.data(), one.data(), y.size()*4) != 0; }
        verdict(!differ, ("2 to 8 rows, bits of one, columns " + std::to_string(cols)).c_str(), differ);
        cudaFree(w); cudaFree(X); cudaFree(Y);
    }
    const int R = 256, cols = 8192, most = 20;                         // the way into a hyper-connection, BF16: one row to 20
    std::vector<uint16_t> raw((size_t)R*cols); vec f(raw.size()), x((size_t)most*cols);
    for (size_t i = 0; i < raw.size(); ++i) { const float v = N(g); uint32_t u; memcpy(&u, &v, 4); raw[i] = (uint16_t)(u >> 16); u = (uint32_t)raw[i] << 16; memcpy(&f[i], &u, 4); }
    for (auto &v : x) v = N(g);
    if (only_host) return;
    std::vector<uint8_t> rec(raw.size()*2); m5r_pack_matrix(M5R_BF16, (const uint8_t *)raw.data(), R, cols, rec.data());
    char *w; CK(cudaMalloc(&w, rec.size())); CK(cudaMemcpy(w, rec.data(), rec.size(), cudaMemcpyHostToDevice));
    float *X = dev(x), *Y = dev(vec((size_t)most*R)); const vec good = mul(f, x, cols);
    for (int T : {1, 3, 8, 20}) {
        m5iq_part p = {}; p.w = w; p.out = Y; p.type = M5R_BF16; p.rows = R; double far = 0;
        const int done = T <= 16 ? m5iq_dense_rows(1, &p, X, T, cols, 0) : m5iq_dense(1, &p, X, T, cols, 0);
        const vec y = host(Y, (size_t)T*R); for (size_t i = 0; i < y.size(); ++i) far = std::max(far, (double)fabsf(y[i] - good[i])/sqrt(cols));
        verdict(done && far < 1e-4, ("BF16 of 8192 columns, rows " + std::to_string(T)).c_str(), far);
    }
    cudaFree(w); cudaFree(X); cudaFree(Y);
}
// The rows of the block after the states `all` of positions S - P .. S - 1: as the card computes them, or in float
static vec states(const vec &all, const vec &anchor, const vec &mask, int P, int S, bool original) {
    const vec ctx = norm(product(big("fc.weight", original), all, 10240, original), get("hidden_norm.weight"));
    vec h = anchor; for (int i = 1; i < 8; ++i) h.insert(h.end(), mask.begin(), mask.end());
    for (int i = 0; i < 5; ++i) {
        const std::string s = "layers." + std::to_string(i) + "."; const auto w = [&](const char *x) { return get(s + x); }; const auto S8 = [&](const char *x) { return small(s + x, original); }; const auto W = [&](const char *x) { return big(s + x, original); };
        vec x = norm(h, w("input_layernorm.weight")), dyn = product(S8("attention_conv.kernel_projection.weight"), x, 2048, original); const vec ab = w("attention_conv.base_kernel"), mb = w("mlp_conv.base_kernel");
        x = conv(x, dyn, 0, ab);
        vec both = ctx; both.insert(both.end(), x.begin(), x.end());
        vec q = norm(product(W("self_attn.q_proj.weight"), x, 2048, original), w("self_attn.q_norm.weight")), k = norm(product(W("self_attn.k_proj.weight"), both, 2048, original), w("self_attn.k_norm.weight")); vec v = product(W("self_attn.v_proj.weight"), both, 2048, original);
        rope(q, 16, [&](int r) { return S + r; }); rope(k, 2, [&](int r) { return S - P + r; });
        if (!original) for (vec *x : {&k, &v}) for (auto &e : *x) e = halved(e);
        vec o(8*2048);
        for (int b = 0; b < 8; ++b) for (int hd = 0; hd < 16; ++hd) { const int m = P + b + 1; std::vector<double> p(m); double top = -1e30, z = 0;
            for (int j = 0; j < m; ++j) { double a = 0; for (int d = 0; d < 128; ++d) a += (double)q[(b*16 + hd)*128 + d]*k[(j*2 + hd/8)*128 + d]; top = std::max(top, p[j] = a/sqrt(128.0)); }
            for (auto &a : p) z += a = exp(a - top);
            for (int j = 0; j < m; ++j) for (int d = 0; d < 128; ++d) o[(b*16 + hd)*128 + d] += (float)(p[j]/z*v[(j*2 + hd/8)*128 + d]); }
        o = conv(product(W("self_attn.o_proj.weight"), o, 2048, original), dyn, 1, ab); for (size_t e = 0; e < h.size(); ++e) h[e] += o[e];
        x = norm(h, w("post_attention_layernorm.weight")); dyn = product(S8("mlp_conv.kernel_projection.weight"), x, 2048, original); x = conv(x, dyn, 0, mb);
        vec a = product(W("mlp.gate_proj.weight"), x, 2048, original); const vec u = product(W("mlp.up_proj.weight"), x, 2048, original); for (size_t e = 0; e < a.size(); ++e) a[e] = a[e]/(1 + expf(-a[e]))*u[e];
        o = conv(product(W("mlp.down_proj.weight"), a, 6144, original), dyn, 1, mb); for (size_t e = 0; e < h.size(); ++e) h[e] += o[e];
    }
    return norm(h, get("norm.weight"));
}
// The proposals after token 1234 from the states of the block and rows of V logits, and their confidence
struct proposals { int token[7]; double prob[7]; };
static proposals propose(const vec &h, const vec &logits, int V, bool original) {
    proposals o; std::vector<int> tok(7*16); vec val(7*16); int prev = 1234;
    const vec hp = product(small("candidate_selector.hidden_projection.weight", original), vec(h.begin() + 2048, h.end()), 2048, original);
    const vec before = original ? get("candidate_selector.predecessor_codebook") : book("candidate_selector.predecessor_codebook"), after = original ? get("candidate_selector.successor_codebook") : book("candidate_selector.successor_codebook");
    for (int r = 0; r < 7; ++r) { const float *x = &logits[(size_t)r*V]; std::vector<int> id(V); std::iota(id.begin(), id.end(), 0);
        std::partial_sort(id.begin(), id.begin() + 16, id.end(), [&](int a, int b) { return x[a] > x[b] || (x[a] == x[b] && a < b); });
        for (int i = 0; i < 16; ++i) { tok[r*16 + i] = id[i]; val[r*16 + i] = x[id[i]]; } }
    for (int i = 0; i < 7; ++i) { double s[16], z = 0; int b = 0;
        for (int j = 0; j < 16; ++j) { double a = 0; for (int e = 0; e < 256; ++e) a += (double)before[(size_t)prev*256 + e]*hp[i*256 + e]*after[(size_t)tok[i*16 + j]*256 + e]; s[j] = val[i*16 + j] + a; if (s[j] > s[b]) b = j; }
        for (double a : s) z += exp(a - s[b]);
        o.token[i] = prev = tok[i*16 + b]; o.prob[i] = 1/z; }
    return o;
}
static double gap(const proposals &a, const proposals &b, int *same) { double far = 0; *same = 0; for (int i = 0; i < 7; ++i) { *same += a.token[i] == b.token[i]; far = std::max(far, fabs(a.prob[i] - b.prob[i])); } return far; }
static void four_bits() {
    const std::string s = "layers.2."; double worst = 0, worst8 = 0;
    for (const char *n : {"mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"}) {
        const vec w = get(s + n); vec e = w; spread(w.size()/32, [&](size_t i) { through8(&e[i*32]); });
        worst = std::max(worst, apart(big(s + n, false), w)); worst8 = std::max(worst8, apart(e, w));
    }
    printf("relative error of the weights: %.4f in 4 bits, %.4f in 8\n", worst, worst8);
    verdict(eight || worst < 0.09, "weights in 4 bits, relative error", worst);
    const vec c = get("candidate_selector.successor_codebook"); const double far = apart(book("candidate_selector.successor_codebook"), c);
    verdict(eight || far < 0.11, "codebook in 4 bits, relative error", far);
}
static int copy_head(void *arg, const float *, float *logits, void *stream) { return cudaMemcpyAsync(logits, arg, (size_t)7*qd_vocab()*4, cudaMemcpyDeviceToDevice, (cudaStream_t)stream) == cudaSuccess; }
int main(int argc, char **argv) {
    std::mt19937 g(7); std::normal_distribution<float> N; size_t bytes;
    if (argc < 2 || (fd = open(argv[1], O_RDONLY)) < 0) return 1;
    uint64_t n; if (pread(fd, &n, 8, 0) != 8) return 1; head.resize(n); data = n + 8; if (pread(fd, &head[0], n, 8) != (ssize_t)n) return 1;
    const char *q8 = getenv("DS4_QWEN4_DRAFT_Q8"); eight = q8 && atoi(q8);
    const char *q4s = getenv("DS4_QWEN4_DRAFT_Q4"); four = q4s && atoi(q4s);
    const bool only_host = argc > 2 && !strcmp(argv[2], "--host");
    four_bits();
    if (!only_host && !m5iq_reserve(512, 10240, &bytes)) return 1;
    rows(g, only_host);
    vec mask(2048), anchor(2048); for (auto &v : mask) v = 0.02f*N(g); for (auto &v : anchor) v = 0.02f*N(g);
    const int P = 40, S = 3000;                                          // 40 states before position 3000: past one turn of the ring
    vec taps[5], all((size_t)P*10240);
    for (int t = 0; t < 5; ++t) { taps[t].resize((size_t)P*2048); for (auto &v : taps[t]) v = N(g); for (int i = 0; i < P; ++i) memcpy(&all[((size_t)i*5 + t)*2048], &taps[t][(size_t)i*2048], 8192); }
    vec l((size_t)8*QD_VOCAB); for (auto &v : l) v = std::round(N(g)*40)/8;             // many ties
    const vec h = states(all, anchor, mask, P, S, false), exact = states(all, anchor, mask, P, S, true);
    { double least = 1; for (int r = 1; r < 8; ++r) least = std::min(least, cosine(&h[r*2048], &exact[r*2048], 2048));
      verdict(least > (four ? 0.80 : 0.97), "states of what the card has, least cosine", least); }
    if (only_host) {                                                  // what the bits do to the confidence, and what the last digit of a float does
        const int V = 65536; vec cut((size_t)7*V), near = all; for (int r = 0; r < 7; ++r) memcpy(&cut[(size_t)r*V], &l[(size_t)r*QD_VOCAB], (size_t)V*4);
        for (auto &v : near) v *= 1 + 1e-6f*N(g);
        const proposals a = propose(h, cut, V, false); int same; double far = gap(a, propose(exact, cut, V, true), &same);
        printf("proposals of the original: %d of 7 the same, largest gap of confidence %.4f\n", same, far);
        far = gap(a, propose(states(near, anchor, mask, P, S, false), cut, V, false), &same);
        verdict(same == 7 && far < 0.05, "inputs that differ by 1e-6, gap of confidence", far);
    }
    if (only_host) { printf(failed ? "%d FAILED\n" : "all good\n", failed); return failed != 0; }
    if (!qd_open(argv[1], mask.data(), 512)) return 1;
    qd_context *c = qd_context_new();

    float *L = dev(l); int tok[8*32]; float val[8*32]; int bad = 0;
    for (int k : {1, 16, 20, 32}) {
        if (!qd_top(L, 8, k, nullptr, 0.0f, tok, val)) return 1;
        for (int r = 0; r < 8; ++r) { const float *x = &l[(size_t)r*QD_VOCAB]; std::vector<int> id(QD_VOCAB); std::iota(id.begin(), id.end(), 0);
            std::partial_sort(id.begin(), id.begin() + k, id.end(), [&](int a, int b) { return x[a] > x[b] || (x[a] == x[b] && a < b); });
            for (int i = 0; i < k; ++i) bad += tok[r*k + i] != id[i] || val[r*k + i] != x[id[i]]; }
    }
    verdict(!bad, "best of a row, ties to the lower index", bad);

    // a penalty on the tokens seen and on those of the block, row after row, against the subtraction on the host
    std::vector<uint32_t> seen(QD_VOCAB/32); for (auto &w : seen) w = g() & g() & g(); int block[8]; bad = 0;
    for (int r = 0; r < 8; ++r) { const float *x = &l[(size_t)std::min(r + 1, 7)*QD_VOCAB]; block[r] = (int)(std::max_element(x, x + QD_VOCAB) - x); }
    block[5] = block[1]; if (!qd_seen(seen.data())) return 1;
    for (float pen : {1.5f, 0.3f, -0.7f}) for (int k : {1, 20}) {
        if (!qd_top(L, 8, k, block, pen, tok, val)) return 1;
        for (int r = 0; r < 8; ++r) { vec x(l.begin() + (size_t)r*QD_VOCAB, l.begin() + (size_t)(r + 1)*QD_VOCAB); std::vector<int> id(QD_VOCAB); std::iota(id.begin(), id.end(), 0);
            for (int i = 0; i < QD_VOCAB; ++i) if ((seen[i >> 5] >> (i & 31) & 1) || std::find(block, block + r + 1, i) != block + r + 1) x[i] -= pen;
            std::partial_sort(id.begin(), id.begin() + k, id.end(), [&](int a, int b) { return x[a] > x[b] || (x[a] == x[b] && a < b); });
            for (int i = 0; i < k; ++i) bad += tok[r*k + i] != id[i] || val[r*k + i] != x[id[i]]; }
    }
    verdict(!bad, "best of a row under a penalty", bad);

    // 33 states as a prompt, then 2, then 5 with 3 more that are refused: the last ones enter together
    const auto feed = [&](qd_context *c) {
        for (int from : {0, 33, 35}) { const int to = from == 0 ? 33 : from == 33 ? 35 : P, more = from == 35 ? 3 : 0;
            for (int t = 0; t < 5; ++t) { vec y(taps[t].begin() + (size_t)from*2048, taps[t].begin() + (size_t)to*2048); y.resize(y.size() + (size_t)more*2048, 9.0f); float *X = dev(y); if (!qd_tap(c, t, X, S - P + from, to - from + more)) return false; CK(cudaDeviceSynchronize()); cudaFree(X); }
            if (from && !qd_taken(c, S - P + from, to - from + more)) return false;
            if (more) qd_rewind(c, S); }
        return true; };
    if (!feed(c)) return 1;
    const int V = (int)qd_vocab(); vec cut((size_t)7*V); for (int r = 0; r < 7; ++r) memcpy(&cut[(size_t)r*V], &l[(size_t)r*QD_VOCAB], (size_t)V*4);
    float *C = dev(cut), *scratch = dev(cut); int out[7]; float prob[7];
    if (!qd_propose(c, anchor.data(), 1234, 0.0f, scratch, copy_head, C, 1, out, prob)) return 1;
    const vec mine = host(qd_states(), 7*2048);
    int graph = 0, unlike = 0;                                        // the second call captures, the third replays; other arguments must reach it
    for (int i = 0; i < 3; ++i) { int o[7]; float p[7]; if (!qd_propose(c, anchor.data(), 1234, 0.0f, scratch, copy_head, C, 1, o, p)) return 1; graph += qd_replayed(c); const vec m = host(qd_states(), 7*2048); unlike += memcmp(o, out, sizeof o) || memcmp(p, prob, sizeof p) || memcmp(m.data(), mine.data(), m.size()*4); }
    { int o[2][7]; float p[2][7];
      for (int i = 0; i < 2; ++i) if (!qd_propose(c, i ? mask.data() : anchor.data(), i ? 77 : 1234, i ? 1.5f : 0.0f, scratch, copy_head, C, 1, o[i], p[i])) return 1;
      qd_context *d = qd_context_new(); if (!d) return 1;             // the same from a context that never saw a graph
      for (int t = 0; t < 5; ++t) { float *X = dev(taps[t]); if (!qd_tap(d, t, X, S - P, P)) return 1; CK(cudaDeviceSynchronize()); cudaFree(X); }
      int q[7]; float r[7]; if (!qd_propose(d, mask.data(), 77, 1.5f, scratch, copy_head, C, 1, q, r)) return 1;
      double far = 0; for (int i = 0; i < 7; ++i) far = std::max(far, (double)fabs(r[i] - p[1][i]));
      verdict(!memcmp(q, o[1], sizeof q) && far < 0.02 && memcmp(p[0], p[1], sizeof r), "a graph with other arguments, gap of confidence", far); qd_context_free(d); }
    printf("%d of 3 blocks came from a graph\n", graph);
    verdict(!unlike && graph >= 2, "blocks of the graph equal to the launches", unlike);
    for (int i = 0; i < 20; ++i) { int o[7]; float p[7]; static std::chrono::steady_clock::time_point t0; if (i == 4) t0 = std::chrono::steady_clock::now(); if (!qd_propose(c, anchor.data(), 1234, 0.0f, scratch, copy_head, C, 1, o, p)) return 1;
        if (i == 19) printf("a block without the head: %.3f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()/16); }

    const auto apart_from = [&](const int *o, const float *p) { const vec m = host(qd_states(), 7*2048); return memcmp(o, out, sizeof out) || memcmp(p, prob, sizeof prob) || memcmp(m.data(), mine.data(), m.size()*4); };
    { cudaStream_t st; CK(cudaStreamCreate(&st)); qd_set_stream(st); int differ = 0, more = 0;      // the graph on the stream of the engine, right behind work it still has
      std::vector<char> big((size_t)64 << 20); char *B; CK(cudaMalloc(&B, big.size()));
      for (int i = 0; i < 3; ++i) { CK(cudaMemsetAsync(B, i, big.size(), st)); int o[7]; float p[7]; if (!qd_propose(c, anchor.data(), 1234, 0.0f, scratch, copy_head, C, 1, o, p)) return 1; more += qd_replayed(c); differ += apart_from(o, p); }
      verdict(!differ && more == 3, "the graph on a stream with work before it", differ); CK(cudaDeviceSynchronize()); qd_set_stream(nullptr); cudaStreamDestroy(st); cudaFree(B); }
    { qd_context_free(c); qd_close(); setenv("DS4_QWEN4_DRAFT_MERGED", "0", 1);                  // a launch for each step, the inputs turned into int8 by one of their own
      if (!qd_open(argv[1], mask.data(), 512) || !(c = qd_context_new())) return 1;
      if (!feed(c)) return 1;                                        // in the same pieces: their products have kernels, and bits, of their own
      double ms = 0; int differ = 0; const auto clock = [] { return std::chrono::steady_clock::now(); };
      for (int i = 0; i < 20; ++i) { const auto t0 = clock(); int o[7]; float p[7]; if (!qd_propose(c, anchor.data(), 1234, 0.0f, scratch, copy_head, C, 1, o, p)) return 1; if (i >= 4) ms += std::chrono::duration<double, std::milli>(clock() - t0).count()/16; differ += apart_from(o, p); }
      printf("the same with a launch for each step: %.3f ms\n", ms);
      verdict(!differ, "merged steps, bits of the separate ones", differ); }

    double worst = 1; for (int b = 0; b < 7; ++b) worst = std::min(worst, cosine(&mine[b*2048], &h[(b + 1)*2048], 2048));
    verdict(worst > 0.995, "states of the block, least cosine", worst);
    proposals card; for (int i = 0; i < 7; ++i) { card.token[i] = out[i]; card.prob[i] = prob[i]; }
    int same; const double far = gap(card, propose(h, cut, V, false), &same);
    verdict(same >= 6, "proposals equal to the plain version, of 7", same); verdict(far < 0.05, "largest gap of confidence", far);
    const double bits = gap(card, propose(exact, cut, V, true), &same);
    printf("against the original weights and inputs: %d of 7 the same, largest gap of confidence %.4f\n", same, bits);
    printf(failed ? "%d FAILED\n" : "all good\n", failed);
    return failed != 0;
}
