// Random matrices in packed records with their values by ggml, and the products of an expert in double precision: what
// tests/test_amd_kernels.cpp (on the processor) and tests/amd_probe.cu (on a card) both compare with.  After cuda/qwen4/qx.cuh.
#pragma once
#include <functional>
#include <string>
extern "C" {
#define DEQ(X) X(8, q8_0) X(12, q4_K) X(16, iq2_xxs) X(17, iq2_xs) X(18, iq3_xxs) X(21, iq3_s) X(22, iq2_s) X(29, iq1_m)
#define X(t, n) void dequantize_row_##n(const void *, float *, int64_t);
DEQ(X)
#undef X
struct ggml_init_params { size_t size; void *mem; bool no_alloc; };
void *ggml_init(ggml_init_params);
}
using namespace qx;
static int failed; static uint64_t sum = 1469598103934665603ull;
static void add(const void *p, size_t n) { for (size_t i = 0; i < n; ++i) sum = (sum ^ ((const uint8_t *)p)[i])*1099511628211ull; }
static void verdict(bool good, const std::string &what, double v) { printf("%-44s %.3g %s\n", what.c_str(), v, good ? "ok" : "FAILED"); failed += !good; }
// The largest error so far.  fmax would forget one that is not a number, and two wrong results can be the same bits: it becomes 1e30 and stays.
static double worst_of(double most, double e) { return e <= most ? most : e == e ? e : 1e30; }
static uint32_t rnd() { static uint32_t s = 2463534242u; s ^= s << 13; s ^= s >> 17; return s ^= s << 5; }
static uint16_t half_of() { return (uint16_t)((8 + rnd()%3) << 10 | (rnd() & 1023)); }
template <class T> struct room { T *p; size_t n; explicit room(size_t k) : p((T *)aligned_alloc(256, (k*sizeof(T) + 511)/256*256)), n(k) { memset((void *)p, 0, n*sizeof(T)); } room(const room &) = delete; ~room() { free(p); } T &operator[](size_t i) { return p[i]; } };

struct matrix {
    int type, rows, cols; std::vector<uint8_t> raw; std::vector<float> y;
    matrix(int ty, int r, int c, uint8_t *rec) : type(ty), rows(r), cols(c), raw((size_t)r*(c/256)*m5r_block_bytes(ty)), y((size_t)r*c) {
        const size_t bb = m5r_block_bytes(ty);
        for (auto &b : raw) b = (uint8_t)(rnd() >> 11);
        for (size_t i = 0; i < raw.size()/bb; ++i) {
            uint8_t *b = raw.data() + i*bb; uint16_t h;
            if (ty == M5R_Q4_K) { h = half_of(); memcpy(b, &h, 2); h = half_of(); memcpy(b + 2, &h, 2); }
            else if (ty == M5R_Q8_0) for (int k = 0; k < 8; ++k) { h = half_of(); memcpy(b + 34*k, &h, 2); }
            else if (ty == M5R_BF16) for (int k = 0; k < 256; ++k) { h = (uint16_t)((rnd() & 1) << 15 | (118 + rnd()%8) << 7 | (rnd() & 127)); memcpy(b + 2*k, &h, 2); }
            else if (ty != M5R_IQ1_M) { h = half_of(); memcpy(b, &h, 2); }
            else for (int k = 0; k < 4; ++k) { h = half_of(); b[49 + 2*k] = (uint8_t)((b[49 + 2*k] & 15) | ((h >> (4*k)) & 15) << 4); }
        }
        m5r_pack_matrix(ty, raw.data(), r, c, rec);
        for (int i = 0; i < r; ++i) {
            const uint8_t *p = raw.data() + (size_t)i*(c/256)*bb; float *o = &y[(size_t)i*c];
            switch (ty) {
#define X(t, n) case t: dequantize_row_##n(p, o, c); break;
            DEQ(X)
#undef X
            default: for (int k = 0; k < c; ++k) { const uint32_t v = (uint32_t)(p[2*k] | p[2*k + 1] << 8) << 16; memcpy(o + k, &v, 4); }
            }
        }
    }
    size_t bytes() const { return raw.size(); }
};

static double silud(double x) { return x/(1 + exp(-x)); }
static void to8(const float *x, int8_t *q, float2 *s, size_t n) {
    for (size_t b = 0; b < n; b += 32) {
        float m = 0; int t = 0; for (int i = 0; i < 32; ++i) m = fmaxf(m, fabsf(x[b + i]));
        const float r = m > 0 ? 127.0f/m : 0; for (int i = 0; i < 32; ++i) t += q[b + i] = (int8_t)rintf(x[b + i]*r);
        s[b/32] = {m/127.0f, m/127.0f*t};
    }
}
struct expert {
    room<uint8_t> w; std::vector<matrix> m;
    static size_t bytes(int t) { return (size_t)QX_FF*(QX_WIDTH/256)*m5r_block_bytes(t); }
    explicit expert(int t, int dt = 0) : w(2*bytes(t) + bytes(dt ? dt : t)) { m.reserve(3); m.emplace_back(t, QX_FF, QX_WIDTH, w.p); m.emplace_back(t, QX_FF, QX_WIDTH, w.p + bytes(t)); m.emplace_back(dt ? dt : t, QX_WIDTH, QX_FF, w.p + 2*bytes(t)); }
};
// h, int8 as the kernel wrote it, against the gated product: at most one step away.  Then `out` against down times that h.
static void compare(const expert &e, const int8_t *q, const float2 *s, const std::function<int(int)> &hq, const std::function<float(int)> &hd, const float *out, double &steps, double &err) {
    std::vector<double> x(QX_WIDTH), y(QX_FF), h(QX_FF); double top = 0, far = 0;
    for (int i = 0; i < QX_WIDTH; ++i) x[i] = (double)q[i]*s[i/32].x;
    for (int r = 0; r < QX_FF; ++r) { double a = 0, b = 0; for (int i = 0; i < QX_WIDTH; ++i) { a += e.m[0].y[(size_t)r*QX_WIDTH + i]*x[i]; b += e.m[1].y[(size_t)r*QX_WIDTH + i]*x[i]; } y[r] = silud(a)*b; }
    for (int r = 0; r < QX_FF; ++r) { h[r] = (double)hq(r)*hd(r); if (h[r] != 0 || y[r] != 0 || hd(r) != 0) steps = worst_of(steps, fabs(h[r] - y[r])/hd(r)); }
    for (int r = 0; r < QX_WIDTH; ++r) { double a = 0; for (int i = 0; i < QX_FF; ++i) a += e.m[2].y[(size_t)r*QX_FF + i]*h[i]; top = fmax(top, fabs(a)); far = worst_of(far, fabs(a - out[r])); }
    err = worst_of(err, far/top);
}

