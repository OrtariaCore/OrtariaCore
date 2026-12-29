// See test_glimmer_kernels.py.
#define __CUDACC__ 1
#define __CUDA_ARCH__ 860
#include "cuda_runtime.h"
#include "cuda_fp16.h"
#define __CUDA_ARCH_ONLY__
#include "cuda/glimmer/mmq.cuh"
static void gl_embed_out(const float (&)[8], float *, int, bool) {}
#include "cuda/glimmer/low.cuh"
#if GL_LOW5
#include "cuda/glimmer/low32.cuh"
#endif
#include <random>
__align__(64) char smem[101376];
namespace gl32 { extern char smem[] __attribute__((alias("smem"))); }  // the same memory, as low32.cuh names it
static std::mt19937 rng(7);
static int bad;
static const int TYPES[9] = {GL_1S, GL_2XXS, GL_2XS, GL_2S, GL_3XXS, GL_3S, GL_4XS, GL_Q4K, GL_Q5K};
static const char *name(int t) { switch (t) { case GL_1S: return "IQ1_S"; case GL_2XXS: return "IQ2_XXS"; case GL_2XS: return "IQ2_XS"; case GL_2S: return "IQ2_S"; case GL_3XXS: return "IQ3_XXS"; case GL_3S: return "IQ3_S"; case GL_4XS: return "IQ4_XS"; case GL_Q4K: return "Q4_K"; } return "Q5_K"; }
template <typename T> static T *room(std::vector<uint4> &v, size_t n) { v.assign((n*sizeof(T) + 15)/16 + 1, uint4{0, 0, 0, 0}); return (T *)v.data(); }

// A random matrix: its records, packed by the kernel, and its values (the decoding is that of the records: test_glimmer_low).
struct matrix { int type, rows, units; std::vector<uint4> rec; std::vector<float> v; std::vector<uint4> rec32; };
static matrix make(int type, int rows, int units) {
    matrix m = {type, rows, units};
    const int nb = gl_low_bytes(type);
    std::vector<uint8_t> x((size_t)rows*units*nb);
    for (auto &b : x) b = (uint8_t)rng();
    for (size_t i = 0; i < x.size(); i += nb) { x[i + 1] = 0x20 | (x[i + 1] & 3); if (type == GL_Q4K || type == GL_Q5K) x[i + 3] = 0x24 | (x[i + 3] & 3); }
    uint8_t *const rec = room<uint8_t>(m.rec, x.size());
    m.v.resize((size_t)rows*units*256);
    gl_low_as(type, [&](auto ty) {
        constexpr int TY = decltype(ty)::value;
        shim_launch(rows/16, 256, [&] { gl_low_pack<TY>(x.data(), rec, units); });
#if GL_LOW5
        uint8_t *const rec32 = room<uint8_t>(m.rec32, x.size());
        shim_launch(rows/32, 256, [&] { gl32::gl_low_pack<TY>(x.data(), rec32, units); });
#endif
        const uint32_t *const lut = gl_low_slot(TY) < 0 ? nullptr : (const uint32_t *)gl_low_tab[gl_low_slot(TY)];
        for (int t = 0; t < rows/16; ++t) for (int u = 0; u < units; ++u) for (int l = 0; l < 32; ++l) {
            gl_low_reg<TY> r;
            gl_low_get<TY>(r, rec + ((size_t)t*units + u)*gl_lt<TY>::REC, l);
            for (int i = 0; i < 2; ++i) for (int s = 0; s < 8; ++s) for (int k = 0; k < 2; ++k) for (int j = 0; j < 4; ++j) {
                const float2 d = gl_low_d(r.o.d[i]);
                const double w = (double)d.x*gl_lt<TY>::UNIT*gl_low_scale<TY>(r.o, i, s, k)*(int8_t)(gl_low_val<TY>(r, i, s, k, l & 3, lut) >> 8*j) - (gl_lt<TY>::MINS ? (double)d.y*gl_low_min<TY>(r.o, i, s) : 0);
                m.v[((size_t)(t*16 + (l >> 2) + 8*i)*units + u)*256 + 32*s + 16*k + 4*(l & 3) + j] = (float)w;
            }
        }
    });
    return m;
}
static double want(const matrix &m, int row, const std::vector<float> &x, int col, double *size) {
    double s = 0, a = 0; const size_t n = (size_t)m.units*256;
    for (size_t i = 0; i < n; ++i) { const double p = (double)m.v[row*n + i]*x[col*n + i]; s += p; a += p*p; }
    *size = sqrt(a) + 1e-30; return s;
}
static void report(const char *what, double worst, double limit) { printf("%s %-60s %.2g\n", worst <= limit ? "ok  " : "FAIL", what, worst); if (!(worst <= limit)) bad = 1; }

#if GL_LOW5                // the kernels of low32.cuh, called with the arguments of the others
static const char *records(const matrix &m) { return (const char *)m.rec32.data(); }
static gl32::gl_low_args as32(const gl_low_args &a) {
    gl32::gl_low_args b = {{}, a.nseg, a.y, a.nunits, a.parts, a.out};
    for (int i = 0; i < a.nseg; ++i) b.s[i] = {a.s[i].w, a.s[i].dst, a.s[i].npairs, a.s[i].type};
    return b;
}
template <int NC, bool GLU> static void launch_few(const gl_low_args &a, int) {
    const gl32::gl_low_args b = as32(a); int tiles = 0; for (int i = 0; i < (GLU ? 1 : b.nseg); ++i) tiles += b.s[i].ntiles;
    shim_launch(tiles*b.parts, 256, [&] { gl32::gl_low_few<NC, GLU>(b); });
    if (a.cmax) shim_launch((b.s[0].ntiles/2 + 7)/8, 256, [&] { const int n = b.s[0].ntiles/2, chunk = blockIdx.x*8 + (threadIdx.x >> 5); if (chunk < n) for (int c = 0; c < NC*8; ++c) {       // gl_low_max has the size of the head in it
        const float2 v = ((const float2 *)(b.s[0].dst + (size_t)c*n*64))[chunk*32 + (threadIdx.x & 31)]; const float m = gl_lane_max<32>(fmaxf(v.x, v.y)); if (!(threadIdx.x & 31)) a.cmax[(size_t)c*n + chunk] = m; } });
}
#define gl_low_read gl32::gl_low_read
#else
static const char *records(const matrix &m) { return (const char *)m.rec.data(); }
template <int NC, bool GLU> static void launch_few(const gl_low_args &a, int blocks) {
    shim_launch(blocks, 256, [&] { gl_low_few<NC, GLU>(a); });
}
#endif

struct few { std::vector<uint4> y; std::vector<float> x; int4 *p; };
static few activations(int units) {
    few a; a.p = room<int4>(a.y, (size_t)units*GL_CG*GL_Y_INT4); a.x.assign((size_t)GL_ROWS*units*256, 0);
    for (int u = 0; u < units; ++u) for (int col = 0; col < GL_ROWS; ++col) {
        int4 *const yg = a.p + (u*GL_CG + (col >> 3))*GL_Y_INT4; const int g = col & 7;
        for (int s = 0; s < 8; ++s) {
            const half dh = __float2half_rn((float)(1 + rng() % 1000)*1e-3f); const float d = __half2float(dh)/GL_DUP;
            ((half *)(yg + 128 + 2*(g >> 1)))[2*s + (g & 1)] = dh;
            for (int w = 0; w < 8; ++w) { uint32_t v = 0; for (int i = 0; i < 4; ++i) { const int q = (int)(rng() % 255) - 127; v |= (uint32_t)(q & 255) << 8*i; a.x[((size_t)col*units + u)*256 + 32*s + 4*w + i] = d*q; }
                ((uint32_t *)(yg + (s >> 1)*32 + 4*g + (w & 3)))[2*(s & 1) + (w >> 2)] = v; }
        }
    }
    return a;
}
template <int NC> static void check_few(std::vector<const matrix *> ms, int parts, int split, bool head) {
    const int units = ms[0]->units; int pairs = 0;
    const few y = activations(units);
    std::vector<std::vector<float>> out;
    gl_low_args a = {}; a.nseg = (int)ms.size(); a.y = y.p; a.nunits = units; a.parts = parts; a.split = split;
    for (auto *m : ms) { out.emplace_back((size_t)parts*GL_ROWS*m->rows, 1e30f); pairs += m->rows/32; }
    for (size_t i = 0; i < ms.size(); ++i) a.s[i] = {records(*ms[i]), out[i].data(), ms[i]->rows/32, ms[i]->type};
    std::vector<float> cmax(GL_ROWS*(size_t)ms[0]->rows/64 + 1, 1e30f); if (head) a.cmax = cmax.data();
    launch_few<NC, false>(a, (pairs*parts*split + 7)/8);
    double worst = 0, wm = 0;
    for (size_t i = 0; i < ms.size(); ++i) for (int c = 0; c < NC*8; ++c) for (int r = 0; r < ms[i]->rows; ++r) {
        double got = 0, size; for (int p = 0; p < parts; ++p) got += out[i][((size_t)p*GL_ROWS + c)*ms[i]->rows + r];
        worst = std::max(worst, fabs(got - want(*ms[i], r, y.x, c, &size))/size);
    }
    if (head) for (int c = 0; c < NC*8; ++c) for (int k = 0; k < ms[0]->rows/64; ++k) { float m = -INFINITY; for (int r = 0; r < 64; ++r) m = std::max(m, out[0][(size_t)c*ms[0]->rows + 64*k + r]); if (cmax[(size_t)c*(ms[0]->rows/64) + k] != m) wm = 1; }
    char what[128]; snprintf(what, sizeof what, "%-8s %zu matrices, %d columns, %d parts, shared by %d%s", name(ms[0]->type), ms.size(), NC*8, parts, split, head ? ", maxima" : ""); report(what, worst + wm, 1e-5);
}
static float silu(double x) { return (float)(x/(1 + exp(-x))); }
template <int NC> static void check_glu(const matrix &up, const matrix &gate, int split) {
    const int units = up.units, ou = up.rows/256;
    const few y = activations(units);
    std::vector<uint4> yo; int4 *const o = room<int4>(yo, (size_t)ou*GL_CG*GL_Y_INT4);
    std::vector<float> part((size_t)ou*GL_CG*64); std::vector<int> cnt(ou);
    gl_low_args a = {{{records(up), nullptr, up.rows/32, up.type}, {records(gate), nullptr, up.rows/32, gate.type}}, 2, y.p, units, 1, split, nullptr, {}};
    a.out.nseg = 1; a.out.nunits = units; a.out.yo = o; a.out.part = part.data(); a.out.cnt = cnt.data();
    launch_few<NC, true>(a, up.rows/32*split/8);
    double worst = 0, ws = 0;
    for (int c = 0; c < NC*8; ++c) for (int u = 0; u < ou; ++u) {
        const int4 *const yg = o + (u*GL_CG + (c >> 3))*GL_Y_INT4; const int g = c & 7; double sum = 0;
        for (int s = 0; s < 8; ++s) {
            const float d = __half2float(((const half *)(yg + 128 + 2*(g >> 1)))[2*s + (g & 1)])/GL_DUP; double e, mx = 0, err = 0;
            for (int i = 0; i < 32; ++i) {
                const int r = u*256 + 32*s + i, w = i >> 2;
                const int q = (int8_t)(((const uint32_t *)(yg + (s >> 1)*32 + 4*g + (w & 3)))[2*(s & 1) + (w >> 2)] >> 8*(i & 3));
                const double z = silu(want(gate, r, y.x, c, &e))*want(up, r, y.x, c, &e);
                mx = std::max(mx, fabs(z)); err = std::max(err, fabs(z - d*q)); sum += d*q;
            }
            worst = std::max(worst, err/(mx + 1e-3)*127);       // in steps: a half, and the rounding of d; less for sums that silu makes vanish
        }
        const float got = ((const float *)(yg + 136))[g]; ws = std::max(ws, fabs(got - sum)/(fabs(sum) + 1e-3));
    }
    for (int n : cnt) if (n % 8 || !n) ws = 1;
    char what[128]; snprintf(what, sizeof what, "%-8s x %s, %d columns, shared by %d: steps", name(up.type), name(gate.type), NC*8, split); report(what, worst + (ws > 1e-3), .57);
}
struct wide { std::vector<uint4> q, s; std::vector<float> x; };
static wide batch(int units, int n) {
    wide a; const int groups = (n + 7)/8; int *q = room<int>(a.q, (size_t)groups*units*GL_YW_INTS); float2 *s = room<float2>(a.s, (size_t)groups*units*8); a.x.assign((size_t)n*units*256, 0);
    for (int col = 0; col < n; ++col) for (int u = 0; u < units; ++u) {
        const size_t b = (size_t)(col >> 3)*units + u; const int g = col & 7; const float d = (float)(1 + rng() % 1000)*1e-3f;
        s[b*8 + g] = {d, 0};
        for (int k = 0; k < 8; ++k) for (int w = 0; w < 8; ++w) { uint32_t v = 0; for (int i = 0; i < 4; ++i) { const int e = (int)(rng() % 255) - 127; v |= (uint32_t)(e & 255) << 8*i; a.x[((size_t)col*units + u)*256 + 32*k + 4*w + i] = d*e; }
            q[b*GL_YW_INTS + (k*32 + 4*g + (w & 3))*2 + (w >> 2)] = (int)v; }
    }
    return a;
}
static void check_read(std::vector<const matrix *> ms, int n, bool glu) {
    const int units = ms[0]->units; int rows = 0;
    const wide y = batch(units, n);
    std::vector<std::vector<float>> out;
    gl_low_rargs a = {{}, (int)ms.size(), {(int *)y.q.data(), (float2 *)y.s.data(), units}, n};
    for (auto *m : ms) { out.emplace_back((size_t)n*m->rows + 1, 1e30f); rows += m->rows; }
    for (size_t i = 0; i < ms.size(); ++i) a.s[i] = {records(*ms[i]), glu && i ? nullptr : out[i].data(), ms[i]->rows/32, ms[i]->type};
    const int blocks = rows/128*((n + GL_LCOLS - 1)/GL_LCOLS);
    if (glu) shim_launch(blocks, 256, [&] { gl_low_read<true>(a); }); else shim_launch(blocks, 256, [&] { gl_low_read<false>(a); });
    double worst = 0, size, e;
    for (size_t i = 0; i < (glu ? 1 : ms.size()); ++i) for (int c = 0; c < n; c += n > 32 ? 7 : 1) for (int r = 0; r < ms[i]->rows; r += 3) {
        double w = want(*ms[i], r, y.x, c, &size);
        if (glu) { const double g = want(*ms[1], r, y.x, c, &e), k = silu(g); w *= k; size = size*(fabs(k) + e); }
        worst = std::max(worst, fabs(out[i][(size_t)c*ms[i]->rows + r] - w)/size);
    }
    if (out[0].back() != 1e30f) worst = 1;
    char what[128]; snprintf(what, sizeof what, "%-8s %s %s, %d columns", name(ms[0]->type), glu ? "x" : "and", ms.size() > 1 ? name(ms[1]->type) : "none", n); report(what, worst, 1e-5);
}
int main(int, char **v) {
    const int part = atoi(v[1]);
    rng.seed(part + 1);
    shim_launch(1, 256, [&] { gl_low_tables(); });
    for (int i = 0; i < 9; ++i) if (i % 6 == part) {
        const int T = TYPES[i], U = TYPES[(i + 4) % 9];
        const matrix a = make(T, 256, 5), b = make(U, 256, 5), d = make(T, 256, 9);
        for (int split : {1, 2, 4, 8}) check_few<3>({&a, &b}, 1, split, false);
        check_few<3>({&d}, 3, 1, false); check_few<2>({&d}, 3, 2, false); check_few<1>({&a}, 1, 1, false);
        check_few<3>({&a}, 1, 1, true); check_few<1>({&a}, 1, 1, true);
        for (int split : {2, 4, 8}) check_glu<3>(a, b, split);
        check_glu<1>(b, a, 2);
        check_read({&a, &b}, 200, false); check_read({&a}, 13, false); check_read({&a, &b}, 200, true); check_read({&b, &a}, 61, true);
    }
    return bad;
}
