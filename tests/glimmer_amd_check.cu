// The kernels of rocm/glimmer against sums in double, and their speed for each shape of the blocks.
//   on a card:       hipcc (make glimmer-amd-check), then ./glimmer-amd-check exact | speed [name]
//   on a processor:  tests/test_glimmer_amd.py, which imitates the instructions of a generation; `exact` only
// Random weights and activations: no model.  `exact` returns 1 when a result is too far or a table changed.
#ifndef GL_AMD
#define GL_AMD 1
#endif
#include "../ds4_glimmer.h"
#include "../cuda/glimmer/layout.cuh"
#include "../cuda/glimmer/mmq.cuh"
#include "../cuda/glimmer/iq3.cuh"
#include "../cuda/glimmer/read.cuh"
#include "../cuda/glimmer/attention.cuh"
#include "../cuda/glimmer/longread.cuh"
#include "../cuda/glimmer/low.cuh"
#include "../cuda/glimmer/sample.cuh"
#include "../cuda/glimmer/dflash2.cuh"
#include "../cuda/glimmer/vision.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <initializer_list>
#include <string>
#include <vector>
#include "../rocm/glimmer/launch.cuh"

static hipStream_t st;
static int bad;
#ifdef __CUDA_ON_CPU__
#define CK(x) (void)0
template <typename T> struct buf {              // memory seen by both sides
    std::vector<uint4> raw; size_t n = 0;
    explicit buf(size_t count = 0, int fill = 0) { make(count, fill); }
    void make(size_t count, int fill = 0) { n = count; raw.assign((count*sizeof(T) + 15)/16 + 16, uint4{}); memset((void *)raw.data(), fill, raw.size()*16); }
    T *h() { return (T *)(((uintptr_t)raw.data() + 63) & ~(uintptr_t)63); }
    T *d() { return h(); }
    void up() {} void down() {}
};
static void sync() {}
#else
#define CK(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { printf("FAIL: %s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(2); } } while (0)
template <typename T> struct buf {
    std::vector<T> host; T *dev = nullptr; size_t n = 0;
    explicit buf(size_t count = 0, int fill = 0) { if (count) make(count, fill); }
    buf(const buf &) = delete; buf(buf &&o) : host(std::move(o.host)), dev(o.dev), n(o.n) { o.dev = nullptr; }
    ~buf() { if (dev) CK(hipFree(dev)); }
    void make(size_t count, int fill = 0) { if (dev) CK(hipFree(dev)); n = count; host.resize(n); memset((void *)host.data(), fill, n*sizeof(T)); CK(hipMalloc(&dev, n*sizeof(T) + 256)); up(); }
    T *h() { return host.data(); }
    T *d() { return dev; }
    void up() { CK(hipStreamSynchronize(st)); CK(hipMemcpy(dev, host.data(), n*sizeof(T), hipMemcpyHostToDevice)); }
    void down() { CK(hipStreamSynchronize(st)); CK(hipGetLastError()); CK(hipMemcpy(host.data(), dev, n*sizeof(T), hipMemcpyDeviceToHost)); }
};
static void sync() { CK(hipStreamSynchronize(st)); }
#endif

static uint64_t seed_ = 1;
static uint32_t rnd() { seed_ = seed_*6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(seed_ >> 32); }
static float uni() { return (float)(int)(rnd() >> 8)*(1.0f/8388608.0f) - 1.0f; }
static float gauss() { return (uni() + uni() + uni() + uni())*0.87f; }
// the largest error so far; std::max would forget one that is not a number
static double worst_of(double most, double e) { return e <= most ? most : e == e ? e : 1e30; }
static void report(const std::string &what, double worst, double limit) { const bool ok = worst <= limit; printf("%s %-72s %.2g\n", ok ? "ok  " : "FAIL", what.c_str(), worst); fflush(stdout); if (!ok) bad = 1; }
static float f16(uint16_t v) { half2 h; const uint32_t w = v; memcpy(&h, &w, 4); return __half22float2(h).x; }
static uint16_t to16(float v) { const half h = __float2half_rn(v); uint16_t o; memcpy(&o, &h, 2); return o; }

// ---- weights --------------------------------------------------------------------------------------
static const int TYPES[10] = {GL_R4, GL_3S, GL_Q4K, GL_1S, GL_2XXS, GL_2XS, GL_2S, GL_3XXS, GL_4XS, GL_Q5K};
static const char *name(int t) {
    switch (t) { case GL_R4: return "Q4_K_1"; case GL_1S: return "IQ1_S"; case GL_2XXS: return "IQ2_XXS"; case GL_2XS: return "IQ2_XS"; case GL_2S: return "IQ2_S";
        case GL_3XXS: return "IQ3_XXS"; case GL_3S: return "IQ3_S"; case GL_4XS: return "IQ4_XS"; case GL_Q4K: return "Q4_K"; }
    return "Q5_K";
}
static __global__ void chk_tables(uint4 *out) { for (int i = threadIdx.x; i < 6*(GL_LUTL/16); i += blockDim.x) out[i] = gl_low_tab[i/(GL_LUTL/16)][i % (GL_LUTL/16)]; }
static std::vector<uint32_t> tables;            // of the card

static std::vector<uint8_t> random_blocks(int type, size_t n) {
    const int t = type == GL_R4 ? GL_Q4K : type, nb = gl_low_bytes(t);
    std::vector<uint8_t> x(n*nb);
    for (auto &b : x) b = (uint8_t)(rnd() >> 5);
    for (size_t i = 0; i < x.size(); i += nb) {
        x[i + 1] = 0x20 | (x[i + 1] & 3);       // d of a size, positive
        if (gla_mins(t)) x[i + 3] = 0x24 | (x[i + 3] & 3);
        if (type == GL_R4) {                    // one scale and one min for the block
            const uint32_t d = x[i + 4] & 63, m = x[i + 8] & 63, h[3] = {(d | (d >> 4) << 6)*0x01010101u, (m | (m >> 4) << 6)*0x01010101u, ((d & 15) | (m & 15) << 4)*0x01010101u};
            memcpy(&x[i + 4], h, 12);
        }
    }
    return x;
}
// 16 rows of a unit -> values, with the functions of low.h that tests/test_glimmer_low.cpp compares with ggml.
static void decode16(int type, const uint8_t *b, size_t stride, float *v, size_t vstride) {
    gla_low_as(type == GL_R4 ? GL_Q4K : type, [&](auto ty) {
        constexpr int TY = decltype(ty)::value;
        typedef gl_lt<TY> T;
        alignas(16) uint8_t rec[4096];
        const int slot = gl_low_slot(TY);
        const uint32_t *const lut = slot < 0 ? nullptr : tables.data() + slot*GL_LUTN;
        for (int g = 0; g < 8; ++g) for (int p = 0; p < T::POS/8; ++p) gl_low_pack_pos<TY>(b + g*stride, b + (g + 8)*stride, rec, g, p);
        for (int l = 0; l < 32; ++l) {
            gl_low_reg<TY> r;
            gl_low_get<TY>(r, rec, l);
            for (int i = 0; i < 2; ++i) for (int s = 0; s < 8; ++s) for (int k = 0; k < 2; ++k) for (int j = 0; j < 4; ++j) {
                const double w = (double)f16((uint16_t)r.o.d[i])*T::UNIT*gl_low_scale<TY>(r.o, i, s, k)*(int8_t)(gl_low_val<TY>(r, i, s, k, l & 3, lut) >> 8*j) - (T::MINS ? (double)f16((uint16_t)(r.o.d[i] >> 16))*gl_low_min<TY>(r.o, i, s) : 0);
                v[((l >> 2) + 8*i)*vstride + 32*s + 16*k + 4*(l & 3) + j] = (float)w;
            }
        }
    });
}
struct matrix { int type, rows, units; buf<char> rec; std::vector<float> v; };
static matrix make(int type, int rows, int units, bool values = true, bool plain = false) {
    matrix m = {type, rows, units, buf<char>((size_t)rows/16*units*gla_bytes(type), 0x55), {}};
    const std::vector<uint8_t> x = random_blocks(type, (size_t)rows*units);
    buf<char> bx(x.size()); buf<int> fail(1);
    memcpy(bx.h(), x.data(), x.size()); bx.up();
    gla_pack(st, type, rows/16, bx.d(), m.rec.d(), units, fail.d(), plain);
    fail.down();
    if (*fail.h()) { printf("FAIL: blocks refused\n"); bad = 1; }
    const size_t nb = x.size()/((size_t)rows*units);
    if (values) { m.v.resize((size_t)rows*units*256); for (int t = 0; t < rows; t += 16) for (int u = 0; u < units; ++u) decode16(type, &x[((size_t)t*units + u)*nb], units*nb, &m.v[((size_t)t*units + u)*256], (size_t)units*256); }
    return m;
}
// The decoding above is that of ggml when these sums are: taken on the day both were equal (test_glimmer_amd.py, with GGML_LIB).
static const uint64_t GOLD[10] = {
#include "glimmer_amd_gold.h"
};
static void check_tables(const char *dump) {
    buf<uint32_t> t((size_t)6*GL_LUTN);
    chk_tables<<<1, 256, 0, st>>>((uint4 *)t.d());
    t.down(); tables.assign(t.h(), t.h() + t.n);
    FILE *f = dump ? fopen(dump, "wb") : nullptr;
    for (int i = 0; i < 10; ++i) {
        seed_ = 1000 + i;
        const std::vector<uint8_t> x = random_blocks(TYPES[i], 1024);
        std::vector<float> v(1024*256);
        const size_t nb = x.size()/1024;
        for (int r = 0; r < 1024; r += 16) decode16(TYPES[i], &x[r*nb], nb, &v[(size_t)r*256], 256);
        uint64_t h = 14695981039346656037ull;
        for (float e : v) { uint32_t w; e += 0.0f; memcpy(&w, &e, 4); h = (h ^ w)*1099511628211ull; }
        if (f) { const int32_t head[2] = {TYPES[i] == GL_R4 ? GL_Q4K : TYPES[i], (int)nb}; fwrite(head, 4, 2, f); fwrite(x.data(), 1, x.size(), f); fwrite(v.data(), 4, v.size(), f); }
        if (GOLD[i] != h) printf("0x%016llxull, // %s\n", (unsigned long long)h, name(TYPES[i]));
        report(std::string("tables and decoding of ") + name(TYPES[i]), GOLD[i] == h ? 0 : 1, 0);
    }
    if (f) fclose(f);
}

// ---- products -------------------------------------------------------------------------------------
// Rows of random values through gl_quant_rows, and the values that its result stands for.
struct active { buf<int4> few; buf<float> subf; buf<int> q; buf<float2> s; buf<uint32_t> subw; std::vector<float> x; int units, n; };
template <bool WIDE> static active activations(int units, int n) {
    active a; a.units = units; a.n = n;
    buf<float> x((size_t)n*units*256);
    for (size_t i = 0; i < x.n; ++i) x.h()[i] = gauss()*(rnd() % 97 ? 1.0f : 6.0f);
    x.up();
    a.x.assign((size_t)n*units*256, 0);
    if (WIDE) { const size_t g = (n + 7)/8; a.q.make(g*units*GL_YW_INTS); a.s.make(g*units*8); a.subw.make(g*units*32); }
    else { a.few.make((size_t)units*GL_CG*GL_Y_INT4); a.subf.make((size_t)units*GL_CG*64); }
    const gl_yout y = {a.few.n ? a.few.d() : nullptr, {a.q.n ? a.q.d() : nullptr, a.s.n ? a.s.d() : nullptr, units}};
    void *const sub = WIDE ? (void *)a.subw.d() : (void *)a.subf.d();
    gl_quant_rows<WIDE, true><<<dim3((units + 3)/4, n), 128, 0, st>>>(x.d(), y, units, sub);
    if (WIDE) { a.q.down(); a.s.down(); } else a.few.down();
    for (int c = 0; c < n; ++c) for (int u = 0; u < units; ++u) for (int s = 0; s < 8; ++s) for (int w = 0; w < 8; ++w) {
        uint32_t v; float d; const int g = c & 7;
        if (WIDE) { const size_t b = (size_t)(c >> 3)*units + u; v = (uint32_t)a.q.h()[b*GL_YW_INTS + (s*32 + 4*g + (w & 3))*2 + (w >> 2)]; d = a.s.h()[b*8 + g].x; }
        else { const int4 *const y = a.few.h() + (u*GL_CG + (c >> 3))*GL_Y_INT4; v = ((const uint32_t *)(y + (s >> 1)*32 + 4*g + (w & 3)))[2*(s & 1) + (w >> 2)]; d = f16(((const uint16_t *)(y + 128 + 2*(g >> 1)))[2*s + (g & 1)])/GL_DUP; }
        for (int i = 0; i < 4; ++i) {
            const size_t at = ((size_t)c*units + u)*256 + 32*s + 4*w + i;
            a.x[at] = d*(int8_t)(v >> 8*i);
            if (fabsf(a.x[at] - x.h()[at]) > 0.6f*d) { printf("FAIL: activations\n"); bad = 1; return a; }
        }
    }
    return a;
}
static double want(const matrix &m, int row, const active &a, int col, double *size) {
    double s = 0, e = 0; const size_t n = (size_t)m.units*256; const float *w = &m.v[row*n], *x = &a.x[col*n];
    for (size_t i = 0; i < n; ++i) { const double p = (double)w[i]*x[i]; s += p; e += p*p; }
    *size = sqrt(e) + 1e-30; return s;
}
static double silu(double x) { return x/(1 + exp(-x)); }
// ms: matrices of one product; glu: up and gate.  n: columns, 0 for 8*NC in the format of a few rows.
template <int NC> static void check_mul(std::vector<const matrix *> ms, int n, bool glu, gla_shape shape) {
    const bool wide = n > 0;
    const int units = ms[0]->units, cols = wide ? n : NC*8;
    active y = wide ? activations<true>(units, n) : activations<false>(units, GL_ROWS);
    std::vector<buf<float>> out; std::vector<gla_seg> s;
    for (auto *m : ms) { out.emplace_back((size_t)cols*m->rows + 8, 0x7E); s.push_back({((matrix *)m)->rec.d(), out.back().d(), m->rows/16, m->type}); }
    (wide ? gla_card.read : gla_card.few) = shape;
    const auto go = [&](std::initializer_list<gla_seg> l) {
        if (wide) gla_read(st, l, glu, {y.q.d(), y.s.d(), units}, y.subw.d(), n, units); else gla_few<NC>(st, l, glu, y.few.d(), y.subf.d(), units);
    };
    if (s.size() == 1) go({s[0]}); else if (s.size() == 2) go({s[0], s[1]}); else go({s[0], s[1], s[2]});
    double worst = 0, size, e; float guard; memset(&guard, 0x7E, 4);
    for (size_t i = 0; i < (glu ? 1 : ms.size()); ++i) {
        const matrix &m = *ms[i]; out[i].down();
        const float *o = out[i].h();
        for (int c = 0; c < cols; c += cols > 40 ? 5 : 1) for (int r = 0; r < m.rows; r += m.rows > 64 ? 3 : 1) {
            double w = want(m, r, y, c, &size);
            if (glu) { const double g = want(*ms[1], r, y, c, &e), k = silu(g); w *= k; size = size*(fabs(k) + e); }
            const double err = fabs(o[(size_t)c*m.rows + r] - w)/size;
            worst = err <= worst ? worst : err;             // NaN stays
            if (!(err == err)) worst = 1e30;
        }
        for (int k = 0; k < 8; ++k) if (memcmp(&o[(size_t)cols*m.rows + k], &guard, 4)) worst = 1e30;
    }
    char what[160]; int l = snprintf(what, sizeof what, "%s", gla_card.order == GLA_W ? "wmma" : "dot4");
    for (auto *m : ms) l += snprintf(what + l, sizeof what - l, " %s", name(m->type));
    snprintf(what + l, sizeof what - l, "%s, %d columns%s, %d waves %d shares %d across", glu ? " glu" : "", cols, wide ? " of a batch" : "", shape.waves, shape.shares, shape.across);
    report(what, worst, 1e-5);
}
static void check_products(int part, int parts) {
    static const gla_shape F[] = {{4, 0, 1}, {2, 1, 1}, {4, 2, 1}, {4, 4, 1}, {8, 1, 1}, {8, 8, 1}, {2, 2, 1}, {8, 2, 1}}, R[] = {{4, 0, 4}, {2, 1, 1}, {4, 2, 2}, {8, 1, 2}, {4, 1, 1}, {8, 4, 2}, {8, 1, 8}};
    int f = 0, r = 0;
    for (int i = 0; i < 10; ++i) {
        const int T = TYPES[i], U = i < 3 ? TYPES[(i + 1) % 3] : TYPES[1 + (i + 3) % 9];
        f += 3; r += 2;
        if (i % parts != part) continue;
        seed_ = 77 + i;
        const matrix a = make(T, 96, 3), b = make(U, 64, 3), c = make(T, 96, 3);
        for (int k = 0; k < 4; ++k) check_mul<3>({&a, &b}, 0, false, F[(f + k) % 8]);
        check_mul<2>({&a}, 0, false, F[f % 8]); check_mul<1>({&b, &a, &c}, 0, false, F[(f + 5) % 8]);
        const matrix gate = make(U, 96, 3);
        check_mul<3>({&a, &gate}, 0, true, F[(f + 2) % 8].waves == 2 ? F[3] : F[(f + 2) % 8]); check_mul<2>({&a, &gate}, 0, true, F[5]); check_mul<1>({&a, &c}, 0, true, F[1]);
        for (int k = 0; k < 3; ++k) check_mul<3>({&a, &b}, k == 0 ? 72 : k == 1 ? 37 : 1, false, R[(r + k) % 7]);
        check_mul<3>({&a, &gate}, 45, true, R[r % 7]); check_mul<3>({&a, &c}, 130, true, R[(r + 3) % 7]);
    }
}
static void check_max() {
    const int rows = 2;
    buf<float> x((size_t)rows*GL_VOCAB), m((size_t)rows*GL_NCHUNK);
    for (size_t i = 0; i < x.n; ++i) x.h()[i] = gauss();
    x.up();
    gla_max<<<dim3((GL_VOCAB/64 + 255)/256, rows), 256, 0, st>>>(x.d(), m.d());
    m.down();
    double worst = 0;
    for (int r = 0; r < rows; ++r) for (int c = 0; c < GL_VOCAB/64; ++c) worst += m.h()[r*GL_NCHUNK + c] != *std::max_element(x.h() + (size_t)r*GL_VOCAB + 64*c, x.h() + (size_t)r*GL_VOCAB + 64*c + 64);
    report("maxima of the chunks of 64 tokens", worst, 0);
}

// ---- tensor cores ---------------------------------------------------------------------------------
struct chk_tensor_args { const uint32_t *in; int *i8, *u8; float *f, *bf; };       // in: [wave][lane][6]
static __global__ void chk_tensor(const chk_tensor_args a) {
    const int at = blockIdx.x*blockDim.x + threadIdx.x;
    const uint32_t *const p = a.in + at*6;
    const uint32_t v[4] = {p[0], p[1], p[2], p[3]};
    int c[4] = {1, 2, 3, 4}, d[4] = {5, 6, 7, 8}; float e[4] = {0.5f, 0.0f, 0.0f, 0.0f}, g[4] = {0.0f, 0.0f, 0.0f, 0.25f};
    gla_tensor_i8(c, p[0], p[1], p[2], p[3], p[4], p[5]); gla_tensor_u8(d, p[0], p[1], p[2], p[3], p[4], p[5]);
    gla_tensor_f16(e, v, p[4], p[5]); gla_tensor_bf16(g, v, p[4], p[5]);
    for (int i = 0; i < 4; ++i) { a.i8[at*4 + i] = c[i]; a.u8[at*4 + i] = d[i]; a.f[at*4 + i] = e[i]; a.bf[at*4 + i] = g[i]; }
}
static float bf(uint16_t v) { const uint32_t w = (uint32_t)v << 16; float f; memcpy(&f, &w, 4); return f; }
static void check_tensor() {
    const int waves = 8;
    for (int kind = 0; kind < 3; ++kind) {      // bytes, halves, bf16
        buf<uint32_t> in((size_t)waves*32*6); buf<int> c(waves*128), d(waves*128); buf<float> f(waves*128), g(waves*128);
        for (size_t i = 0; i < in.n; ++i) {
            const auto h = [&] { const float v = gauss(); uint32_t w; memcpy(&w, &v, 4); return (uint32_t)(kind == 2 ? w >> 16 : to16(v)); };
            in.h()[i] = kind ? h() | h() << 16 : rnd();
        }
        in.up();
        chk_tensor<<<waves/4, 128, 0, st>>>({in.d(), c.d(), d.d(), f.d(), g.d()});
        c.down(); d.down(); f.down(); g.down();
        double worst = 0;
        for (int w = 0; w < waves; ++w) for (int l = 0; l < 32; ++l) for (int j = 0; j < 4; ++j) {
            const int row = (l >> 2) + 8*(j >> 1), col = 2*(l & 3) + (j & 1); long si = 0, su = 0; double sf = 0, sb = 0, size = 0;
            const auto A = [&](int k) { return in.h()[(w*32 + 4*(row & 7) + (k & 3))*6 + 2*(k >> 2) + (row >> 3)]; };          // word k of 8
            const auto B = [&](int k) { return in.h()[(w*32 + 4*col + (k & 3))*6 + 4 + (k >> 2)]; };
            for (int k = 0; k < 8; ++k) {
                for (int e = 0; e < 4; ++e) { si += (int8_t)(A(k) >> 8*e)*(int8_t)(B(k) >> 8*e); su += (uint8_t)(A(k) >> 8*e)*(int8_t)(B(k) >> 8*e); }
                for (int e = 0; e < 2; ++e) {
                    const uint16_t x = (uint16_t)(A(k) >> 16*e), y = (uint16_t)(B(k) >> 16*e);
                    if (kind == 1) { sf += (double)f16(x)*f16(y); size += fabs((double)f16(x)*f16(y)); }
                    if (kind == 2) { sb += (double)bf(x)*bf(y); size += fabs((double)bf(x)*bf(y)); }
                }
            }
            const int at = (w*32 + l)*4 + j;
            if (kind == 0) worst += (c.h()[at] != si + j + 1) + (d.h()[at] != su + j + 5);
            else worst = worst_of(worst, kind == 1 ? fabs(f.h()[at] - sf - (j ? 0 : 0.5))/size : fabs(g.h()[at] - sb - (j == 3 ? 0.25 : 0))/size);
        }
        report(kind == 0 ? "tensor cores with dot4: s8 and u8" : kind == 1 ? "tensor cores with dot2: f16" : "tensor cores with fma: bf16", worst, kind ? 1e-6 : 0);
    }
}

// ---- attention ------------------------------------------------------------------------------------
static __global__ void chk_store(const float *x, char *cells, int n, int bytes, bool q4) {     // vectors of 128 values
    const int i = blockIdx.x*(blockDim.x/16) + (threadIdx.x >> 4);
    float v[8];
    for (int e = 0; e < 8; ++e) v[e] = i < n ? x[(int64_t)i*128 + (threadIdx.x & 15)*8 + e] : 0.0f;
    if (threadIdx.x < blockDim.x) { static_assert(GL_F16V == 256, "cells"); alignas(16) char none[256]; gl_store_cell(i < n ? cells + (int64_t)i*bytes : none, v, q4); }
}
struct cellsof { buf<char> b; std::vector<float> v; };          // [cell][head][128]
static cellsof fill(int cells, int nkv, bool q4, float scale) {
    const int n = cells*nkv, bytes = q4 ? GL_Q4V : GL_F16V;
    cellsof c; c.b.make((size_t)n*bytes); c.v.resize((size_t)n*128);
    buf<float> x((size_t)n*128);
    for (size_t i = 0; i < x.n; ++i) x.h()[i] = gauss()*scale;
    x.up();
    chk_store<<<(n + 15)/16, 256, 0, st>>>(x.d(), c.b.d(), n, bytes, q4);
    c.b.down();
    double worst = 0;
    for (int i = 0; i < n; ++i) for (int d = 0; d < 128; ++d) {
        const char *p = c.b.h() + (size_t)i*bytes; float v, step = 0;
        if (q4) { const uint32_t *b = (const uint32_t *)p + 5*(d >> 5); step = f16((uint16_t)b[0]); v = f16((uint16_t)(b[0] >> 16)) + step*(float)((b[1 + ((d & 31) >> 3)] >> 4*(d & 7)) & 15); }
        else v = f16(((const uint16_t *)p)[d]);
        c.v[(size_t)i*128 + d] = v;
        worst = worst_of(worst, (double)fabsf(v - x.h()[(size_t)i*128 + d]) - (q4 ? 0.52*step : 0));
    }
    if (worst > 2e-3*scale) report("cells of the cache", worst, 0);
    return c;
}
// Softmax of a row over the keys it sees, in double.
struct attn_case { const char *what; int nq, nkv, rows, pos0, window, mask, splits; bool q4, decode; };
static void check_attn(const attn_case &c, int lng = 0) {
    const int heads = GL_NHEAD, cells = c.mask < 0 ? c.pos0 + c.rows + 64 : c.mask + 1;
    cellsof K = fill(cells, c.nkv, c.q4, 1.0f), V = fill(cells, c.nkv, c.q4, 1.0f), PK = fill(GL_ROWS, c.nkv, c.q4, 1.0f), PV = fill(GL_ROWS, c.nkv, c.q4, 1.0f);
    buf<uint32_t> q((size_t)c.rows*GL_QDIM/2), out((size_t)c.splits*c.rows*GL_QDIM/2, 0x7E); buf<float2> ms((size_t)c.splits*c.rows*heads); buf<gl_params> p(1);
    for (size_t i = 0; i < q.n; ++i) q.h()[i] = to16(gauss()*2) | (uint32_t)to16(gauss()*2) << 16;
    p.h()->pos0 = c.pos0; p.h()->n = c.rows;
    for (int i = 0; i < GL_ROWS; ++i) { p.h()->depth[i] = i ? 1 + (i - 1)/3 : 0; p.h()->anc[i] = 1u << i | (i ? p.h()->anc[(i - 1)/3] : 0); }
    q.up(); p.up();
    const gl_attn_args a = {q.d(), {K.b.d(), V.b.d(), PK.b.d(), PV.b.d(), c.mask, c.window, c.q4, c.nkv}, p.d(), out.d(), ms.d(), c.rows, c.splits, c.decode};
    const dim3 blocks(c.nq == 16 ? (c.rows + 7)/8 : (c.rows + 15)/16*1, c.nkv, c.splits);
    if (lng) {                                  // as gl_attn_long
        const gl_lwork w = gl_long_work(c.rows, 5); const size_t S = lng, rows = (size_t)(w.full + w.pieces)*GL_LQ*16;
        buf<uint32_t> k(2*S*32 + 64), v(2*S*32 + 64); buf<float> sk(2*S), sv(2*S), sum(rows*128); buf<float2> m(rows);
        gl_long l; l.seg = lng; l.k = k.d(); l.v = v.d(); l.sk = sk.d(); l.sv = sv.d(); l.sum = sum.d(); l.ms = m.d();
        for (int first = 0, end = c.pos0 + c.rows; first < end; first += lng) {
            const int n = std::min(lng, end - first);
            gl_long_prepare<false><<<dim3((n + GL_LT - 1)/GL_LT*(GL_LT/32), 2), 256, 0, st>>>(a.kv.k, l, first, n);
            gl_long_prepare<true><<<dim3((n + GL_LT - 1)/GL_LT*(GL_LT/32), 2), 256, 0, st>>>(a.kv.v, l, first, n);
            gl_long_attn<<<w.full + w.pieces, GL_LQ*32, 2*GL_LNT*sizeof(gl_ltile), st>>>(a.q, l, a.p, w, c.rows, first, n);
        }
        gl_long_join<<<c.rows, 1024, 0, st>>>(l, a.out, a.ms, w);
        sync();
    } else if (c.nq == 4) gla_attend<false, 4>(st, blocks, a);
    else if (c.q4) gla_attend<true, 16>(st, blocks, a); else gla_attend<false, 16>(st, blocks, a);
    out.down(); ms.down();
    double worst = 0, off = 0, norm = 0;
    for (int r = 0; r < c.rows; r += lng ? 5 : 1) for (int h = 0; h < heads; h += lng || c.rows > 24 ? 3 : 1) {
        const int kvh = h/c.nq, qpos = c.pos0 + (c.decode ? p.h()->depth[r] : r), lo = c.window ? std::max(0, qpos - c.window + 1) : 0, hi = c.decode ? c.pos0 - 1 : qpos;
        float qv[128]; for (int d = 0; d < 128; ++d) qv[d] = f16((uint16_t)(q.h()[((size_t)r*GL_QDIM + h*128 + d)/2] >> 16*(d & 1)));
        std::vector<std::pair<double, const float *>> see; double top = -1e30;
        const auto add = [&](const cellsof &k, const cellsof &v, size_t cell) { double s = 0; const float *x = &k.v[(cell*c.nkv + kvh)*128]; for (int d = 0; d < 128; ++d) s += (double)qv[d]*x[d]; s /= sqrt(128.0); top = std::max(top, s); see.push_back({s, &v.v[(cell*c.nkv + kvh)*128]}); };
        for (int k = lo; k <= hi; ++k) add(K, V, k & c.mask);
        if (c.decode) for (int k = 0; k < GL_ROWS; ++k) if (p.h()->anc[r] >> k & 1) add(PK, PV, k);
        double sum = 0, w[128] = {}, got[128] = {}, gs = 0; float gt = -1e30f;
        for (auto &e : see) { const double x = exp(e.first - top); sum += x; for (int d = 0; d < 128; ++d) w[d] += x*e.second[d]; }
        for (int s = 0; s < c.splits; ++s) { const float2 m = ms.h()[((size_t)s*c.rows + r)*heads + h]; if (m.y > 0) gt = std::max(gt, m.x); }
        for (int s = 0; s < c.splits; ++s) {
            const float2 m = ms.h()[((size_t)s*c.rows + r)*heads + h]; const double x = m.y > 0 ? m.y*exp((double)m.x - gt) : 0; gs += x;
            if (x > 0) for (int d = 0; d < 128; ++d) got[d] += x*f16((uint16_t)(out.h()[(((size_t)s*c.rows + r)*GL_QDIM + h*128 + d)/2] >> 16*(d & 1)));
        }
        for (int d = 0; d < 128; ++d) { const double e = fabs(got[d]/gs - w[d]/sum); worst = e <= worst ? worst : e; if (!(e == e)) worst = 1e30; off += e*e; norm += w[d]/sum*w[d]/sum; }
    }
    char what[160]; snprintf(what, sizeof what, "%s attention, %s: %d rows, %d keys, %d ranges", lng ? "long" : gla_card.order == GLA_W ? "wmma" : "dot2", c.what, c.rows, c.pos0 + c.rows, c.splits);
    report(what, lng ? sqrt(off/norm) : worst, lng ? 0.03 : 2e-3);
}
static void check_attention() {
    check_attn({"local, decoding", 16, 2, 24, 300, 100, 255, 3, false, true});
    check_attn({"global, decoding", 16, 2, 24, 211, 0, -1, 4, true, true});
    check_attn({"local, a batch", 16, 2, 40, 170, 100, 255, 1, false, false});
    check_attn({"global, a batch", 16, 2, 37, 0, 0, -1, 1, true, false});
    check_attn({"global, a batch in ranges", 16, 2, 9, 130, 0, -1, 3, true, false});
    check_attn({"draft", 4, GL_DNKV, 16, 90, 64, 127, 3, false, true});
}
static void check_long() { check_attn({"global, a batch", 16, 2, 50, 300, 0, -1, 1, true, false}, 256); }
static void check_vision() {
    const int n = 200;
    buf<uint32_t> q((size_t)n*GL_VE/2), k((size_t)n*GL_VE/2), v((size_t)n*GL_VE/2); buf<uint2> out((size_t)((n + 7)/8)*(GL_VE/16)*32); buf<gl_vwork> w(3);
    for (buf<uint32_t> *b : {&q, &k, &v}) { for (size_t i = 0; i < b->n; ++i) b->h()[i] = to16(gauss()*1.5f) | (uint32_t)to16(gauss()*1.5f) << 16; b->up(); }
    w.h()[0] = {0, 88, 0, 88}; w.h()[1] = {88, 37, 88, 125}; w.h()[2] = {128, 72, 0, 200}; w.up();
    gla_v_attend(st, dim3(GL_VH, 3), q.d(), k.d(), v.d(), out.d(), w.d());
    out.down();
    double worst = 0;
    const auto at = [](buf<uint32_t> &b, int r, int i) { return (double)f16((uint16_t)(b.h()[((size_t)r*GL_VE + i)/2] >> 16*(i & 1))); };
    for (int j = 0; j < 3; ++j) for (int r = w.h()[j].q0; r < w.h()[j].q0 + w.h()[j].nq; r += 7) for (int h = 0; h < GL_VH; h += 5) {
        std::vector<double> s; double top = -1e30, sum = 0;
        for (int x = w.h()[j].k0; x < w.h()[j].k1; ++x) { double e = 0; for (int d = 0; d < GL_VD; ++d) e += at(q, r, h*GL_VD + d)*at(k, x, h*GL_VD + d); s.push_back(e/sqrt((double)GL_VD)); top = std::max(top, s.back()); }
        for (double &e : s) sum += e = exp(e - top);
        for (int d = 0; d < GL_VD; ++d) {
            double e = 0; for (size_t x = 0; x < s.size(); ++x) e += s[x]*at(v, w.h()[j].k0 + (int)x, h*GL_VD + d);
            const uint2 o = out.h()[((size_t)(r >> 3)*(GL_VE/16) + (h*GL_VD + d)/16)*32 + 4*(r & 7) + (d & 7)/2]; const uint32_t word = (d >> 3) & 1 ? o.y : o.x;
            const double z = fabs(f16((uint16_t)(word >> 16*(d & 1))) - e/sum); worst = z <= worst ? worst : z; if (!(z == z)) worst = 1e30;
        }
    }
    report(std::string(gla_card.order == GLA_W ? "wmma" : "dot2") + " attention of the images", worst, 3e-3);
}

// ---- speed, on a card only -------------------------------------------------------------------------
// The memory read by `waves` waves in all: each takes 4 x 32 values, then the next ones after those of all the others.  Every value once.
static __host__ __device__ __forceinline__ size_t chk_band_at(size_t wave, int lane, size_t round, int k, size_t waves) { return ((round*waves + wave)*4 + k)*32 + lane; }
static void check_band() {
    const size_t n = 12*4*32*24; std::vector<int> seen(n);
    for (int waves : {1, 6, 12, 24}) {
        std::fill(seen.begin(), seen.end(), 0);
        for (int w = 0; w < waves; ++w) for (int l = 0; l < 32; ++l) for (size_t r = 0; chk_band_at(w, l, r, 3, waves) < n; ++r) for (int k = 0; k < 4; ++k) ++seen[chk_band_at(w, l, r, k, waves)];
        report("the memory of the speed test, by " + std::to_string(waves) + " waves: values not read once", (double)(n - std::count(seen.begin(), seen.end(), 1)), 0);
    }
}
#ifndef __CUDA_ON_CPU__
static __global__ void chk_band(const uint4 *x, size_t n, uint32_t *out) {      // reads all of x
    uint32_t s = 0; const size_t waves = (size_t)gridDim.x*(blockDim.x/32), wave = (size_t)blockIdx.x*(blockDim.x/32) + (threadIdx.x >> 5); const int lane = threadIdx.x & 31;
    for (size_t r = 0; chk_band_at(wave, lane, r, 3, waves) < n; ++r) for (int k = 0; k < 4; ++k) { const uint4 v = x[chk_band_at(wave, lane, r, k, waves)]; s += v.x ^ v.y ^ v.z ^ v.w; }
    if (s == 0x12345678u) out[0] = s;
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct trial { std::string what; double bytes; std::function<void()> go; std::vector<double> ms; };
static void race(std::vector<trial> &t, double budget) {        // each order then its reverse, the median of all
    for (auto &x : t) { x.go(); sync(); }
    const double end = now() + budget;
    for (int round = 0; round < 64 && (round < 2 || now() < end); ++round) for (size_t j = 0; j < t.size(); ++j) {
        trial &x = t[round & 1 ? t.size() - 1 - j : j];
        sync(); const double t0 = now(); for (int k = 0; k < 8; ++k) x.go(); sync(); x.ms.push_back((now() - t0)*125);
    }
    for (auto &x : t) { std::sort(x.ms.begin(), x.ms.end()); const double m = x.ms[x.ms.size()/2]; printf("%-62s\t%.3f ms\t%.3f-%.3f\t%.0f GB/s\t%zu\n", x.what.c_str(), m, x.ms.front(), x.ms.back(), x.bytes/m*1e-6, x.ms.size()); }
    fflush(stdout);
}
static void speed(const char *only) {
    const auto skip = [&](const char *n) { return only && !strstr(n, only); };
    if (!skip("memory")) {
        buf<uint32_t> o(1); const size_t n = (size_t)768 << 20; uint4 *x; CK(hipMalloc(&x, n)); CK(hipMemsetAsync(x, 1, n, st));
        std::vector<trial> t;
        for (int waves : {2, 4, 8}) for (int per : {4, 8, 16}) { char w[64]; snprintf(w, sizeof w, "memory, %d waves, %d waves a SIMD", waves, per); const int blocks = gla_card.cus*2*per/waves; t.push_back({w, (double)n, [=, &o] { chk_band<<<blocks, waves*32, 0, st>>>(x, n/16, o.d()); }}); }
        race(t, 20); CK(hipFree(x));
    }
    const std::vector<gla_shape> fs = {{2, 0, 1}, {4, 1, 1}, {4, 2, 1}, {4, 4, 1}, {8, 1, 1}, {8, 2, 1}, {8, 4, 1}}, rs = {{2, 1, 1}, {4, 1, 1}, {4, 1, 2}, {4, 1, 4}, {8, 1, 1}, {8, 1, 2}, {8, 1, 4}, {8, 1, 8}};
    const int most = gla_card.gen >= 11 ? 2 : 1;
    for (int ord = 0; ord < most; ++ord) {
        gla_card.order = most == 2 && !ord ? GLA_W : GLA_D;
        const char *how = gla_card.order == GLA_W ? "wmma" : "dot";
        for (int T : {(int)GL_R4, (int)GL_3S, (int)GL_Q4K, (int)GL_2XXS, (int)GL_2S, (int)GL_3XXS}) {
            if (skip(name(T))) continue;
            matrix up = make(T, GL_FF, 26, false), gate = make(T, GL_FF, 26, false), down = make(T, GL_EMBD, 78, false);
            active y = activations<false>(78, GL_ROWS); const int N = 256; active z = activations<true>(78, N);
            buf<float> o((size_t)N*GL_FF);
            const double b1 = 2.0*GL_FF/16*26*gla_bytes(T), b2 = (double)GL_EMBD/16*78*gla_bytes(T);
            const gla_seg u = {up.rec.d(), o.d(), GL_FF/16, T}, g = {gate.rec.d(), nullptr, GL_FF/16, T}, d = {down.rec.d(), o.d(), GL_EMBD/16, T};
            std::vector<trial> t; char w[96];
            for (const auto &s : fs) { snprintf(w, sizeof w, "%s %s, up x gate, 24 rows, %d,%d", how, name(T), s.waves, s.shares); t.push_back({w, b1, [=, &y] { gla_card.few = s; gla_few<3>(st, {u, g}, true, y.few.d(), y.subf.d(), 26); }}); }
            race(t, 6); t.clear();
            for (const auto &s : fs) { snprintf(w, sizeof w, "%s %s, down, 24 rows, %d,%d", how, name(T), s.waves, s.shares); t.push_back({w, b2, [=, &y] { gla_card.few = s; gla_few<3>(st, {d}, false, y.few.d(), y.subf.d(), 78); }}); }
            race(t, 6); t.clear();
            for (const auto &s : rs) { snprintf(w, sizeof w, "%s %s, up x gate, 256 columns, %d,%d,%d", how, name(T), s.waves, s.shares, s.across); t.push_back({w, b1, [=, &z] { gla_card.read = s; gla_read(st, {u, g}, true, {z.q.d(), z.s.d(), 26}, z.subw.d(), N, 26); }}); }
            race(t, 8);
        }
        if (skip("attention")) continue;
        std::vector<trial> t; std::vector<void *> keep;
        for (int q4 = 0; q4 < 2; ++q4) for (int rows : {24, 1024}) {
            const int cells = 4096, bytes = q4 ? GL_Q4V : GL_F16V, ns = rows == 24 ? 13 : 1; const bool dec = rows == 24;
            char *mem; const size_t cb = (size_t)cells*2*bytes, qb = (size_t)rows*GL_QDIM*2; CK(hipMalloc(&mem, 4*cb + qb + ns*(qb + (size_t)rows*GL_NHEAD*8) + 65536));
            CK(hipMemsetAsync(mem, 0x11, 4*cb + qb, st));
            gl_params *p; CK(hipMalloc(&p, sizeof *p)); keep.push_back(mem); keep.push_back(p); gl_params h = {}; h.pos0 = dec ? 3000 : 2000; for (int i = 0; i < GL_ROWS; ++i) { h.depth[i] = i; h.anc[i] = (2u << i) - 1; } CK(hipMemcpy(p, &h, sizeof h, hipMemcpyHostToDevice));
            const gl_attn_args a = {(uint32_t *)(mem + 4*cb), {mem, mem + cb, mem + 2*cb, mem + 3*cb, cells - 1, q4 ? 0 : GL_WINDOW, q4, 2}, p, (uint32_t *)(mem + 4*cb + qb), (float2 *)(mem + 4*cb + qb + ns*qb), rows, ns, dec};
            char w[96]; snprintf(w, sizeof w, "%s attention, %s cells, %d rows over 3000 keys", how, q4 ? "Q4" : "F16", rows);
            t.push_back({w, 2.0*3000*2*bytes, [=] { const dim3 b((a.nrows + 7)/8, 2, a.nsplit); if (a.kv.q4) gla_attend<true, 16>(st, b, a); else gla_attend<false, 16>(st, b, a); }});
        }
        race(t, 10); sync();
        for (void *k : keep) CK(hipFree(k));
    }
}
#endif

int main(int argc, char **argv) {
    const char *what = argc > 1 ? argv[1] : "exact";
#ifdef __CUDA_ON_CPU__
    const char *e = gla_choose(GLA_GEN, 60);
    if (argc > 3 && !strcmp(argv[3], "dot")) gla_card.order = GLA_D;
#else
    int n = 0; hipDeviceProp_t c;
    if (hipGetDeviceCount(&n) != hipSuccess || !n) { puts("no Radeon card that ROCm can use"); return 2; }
    CK(hipGetDeviceProperties(&c, 0));
    printf("%s, %s, %d processors, %zu MiB\n", c.name, c.gcnArchName, c.multiProcessorCount, (size_t)c.totalGlobalMem >> 20);
    if (!gla_gen(c.gcnArchName)) { puts("not a card of this build"); return 2; }
    const char *e = gla_choose(gla_gen(c.gcnArchName), c.multiProcessorCount);
    CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
#endif
    if (e) { puts(e); return 2; }
    gl_low_tables<<<1, 256, 0, st>>>();
    const int part = argc > 2 && strcmp(what, "speed") ? atoi(argv[2]) : -1;       // a share of the checks: tests/test_glimmer_amd.py
#ifndef __CUDA_ON_CPU__
    if (!strcmp(what, "speed")) { speed(argc > 2 ? argv[2] : nullptr); return bad; }
    for (int order = 0; order < (gla_card.gen >= 11 ? 2 : 1); ++order) {
        if (order) gla_card.order = gla_card.order == GLA_W ? GLA_D : GLA_W;
#endif
    check_tables(argc > 4 ? argv[4] : nullptr);
    if (part < 0) check_products(0, 1); else if (part < 10) check_products(part, 10);
    if (part < 0 || part == 10) { seed_ = 5; check_tensor(); check_vision(); check_max(); check_band(); }
    if (part < 0 || part == 11) { seed_ = 6; check_attention(); }
    if (part < 0 || part == 12) { seed_ = 7; check_long(); }
#ifndef __CUDA_ON_CPU__
    }
#endif
    puts(bad ? "FAIL" : "PASS");
    return bad;
}
