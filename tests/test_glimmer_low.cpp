// The low-bit records of Muse Glimmer against ggml's dequantization, on the processor: random blocks, or those of a model.
// make test-glimmer-low GGML_LIB=<directory of libggml-base.so> [GLIMMER_MODEL=..]
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "../cuda/mmq/ggml-common.h"
#include "../cuda/glimmer/low.h"
#include "../ds4_glimmer.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
extern "C" {
void dequantize_row_q4_K(const void *, float *, int64_t); void dequantize_row_q5_K(const void *, float *, int64_t);
void dequantize_row_iq1_s(const void *, float *, int64_t); void dequantize_row_iq2_xxs(const void *, float *, int64_t);
void dequantize_row_iq2_xs(const void *, float *, int64_t); void dequantize_row_iq2_s(const void *, float *, int64_t);
void dequantize_row_iq3_xxs(const void *, float *, int64_t); void dequantize_row_iq3_s(const void *, float *, int64_t);
void dequantize_row_iq4_xs(const void *, float *, int64_t);
float ggml_fp16_to_fp32(uint16_t);
}
static const uint8_t *table(int ty) {
    switch (ty) {
        case GL_2XXS: return (const uint8_t *)iq2xxs_grid; case GL_2XS: return (const uint8_t *)iq2xs_grid; case GL_2S: return (const uint8_t *)iq2s_grid;
        case GL_3XXS: return (const uint8_t *)iq3xxs_grid; case GL_3S: return (const uint8_t *)iq3s_grid;
        case GL_1S: return (const uint8_t *)iq1s_grid_gpu;
        default: return nullptr;
    }
}
static int bad;
// A record from 16 rows of blocks, then the 256 values of each row as the lanes of a product find them.
template <int TY> static void check(const char *name, void (*deq)(const void *, float *, int64_t), const uint8_t *blocks, size_t n, const char *from) {
    typedef gl_lt<TY> T;
    const int bytes = gl_low_bytes(TY);
    std::vector<uint32_t> rec(T::REC/4), lut(GL_LUTN); uint8_t *const R = (uint8_t *)rec.data();
    for (int i = 0; T::BITS && i < GL_LUTN; ++i) lut[i] = gl_low_entry<TY>(i, (const uint32_t *)table(TY));
    std::vector<float> want(16*256), got(16*256); double worst = 0; size_t wrong = 0;
    for (size_t t = 0; t + 16 <= n; t += 16) {
        const uint8_t *const b = blocks + t*bytes;
        for (int g = 0; g < 8; ++g) for (int p = 0; p < T::POS/8; ++p) gl_low_pack_pos<TY>(b + g*bytes, b + (g + 8)*bytes, R, g, p);
        for (int r = 0; r < 16; ++r) deq(b + r*bytes, &want[r*256], 256);
        std::vector<float> size(16*8, 0.0f);
        for (int l = 0; l < 32; ++l) {
            gl_low_reg<TY> x;
            gl_low_get<TY>(x, R, l);
            for (int i = 0; i < 2; ++i) for (int s = 0; s < 8; ++s) for (int k = 0; k < 2; ++k) {
                const int r = (l >> 2) + 8*i; const uint32_t v = gl_low_val<TY>(x, i, s, k, l & 3, lut.data());
                const float d = ggml_fp16_to_fp32((uint16_t)x.o.d[i])*T::UNIT, m = T::MINS ? ggml_fp16_to_fp32((uint16_t)(x.o.d[i] >> 16))*(float)gl_low_min<TY>(x.o, i, s) : 0;
                size[r*8 + s] = fabsf(m);
                for (int j = 0; j < 4; ++j) got[r*256 + 32*s + 16*k + 4*(l & 3) + j] = d*(float)gl_low_scale<TY>(x.o, i, s, k)*(float)(int8_t)(v >> 8*j) - m;
            }
        }
        for (int i = 0; i < 16*256; ++i) {
            const float e = fabsf(got[i] - want[i]);
            if (!(e <= (T::MINS ? 1e-6f*(fabsf(want[i]) + size[i >> 5]) : 0.0f))) ++wrong;
            if (e > worst) worst = e;
        }
    }
    bad += wrong != 0 || n < 16;
    printf("%s %-8s %8zu %s blocks, %zu values differ, worst %.3g\n", wrong || n < 16 ? "FAIL" : "ok  ", name, n, from, wrong, worst);
}
int main(int c, char **v) {
    char err[256] = ""; glf_file *f = c > 1 && v[1][0] ? glf_open(v[1], err, sizeof err) : nullptr;
    if (c > 1 && v[1][0] && !f) { puts(err); return 1; }
#define EACH(X) X(GL_1S, iq1_s) X(GL_2XXS, iq2_xxs) X(GL_2XS, iq2_xs) X(GL_2S, iq2_s) X(GL_3XXS, iq3_xxs) X(GL_3S, iq3_s) X(GL_4XS, iq4_xs) X(GL_Q4K, q4_K) X(GL_Q5K, q5_K)
#define RANDOM(T, KIND) { const int b = gl_low_bytes(T); std::vector<uint8_t> x((size_t)4096*b); srand(1); for (uint8_t &y : x) y = (uint8_t)(rand() >> 7); \
        for (int i = 0; i < 4096; ++i) { x[(size_t)i*b + 1] = 0x10 | (x[(size_t)i*b + 1] & 0x83); if (gl_lt<T>::MINS) x[(size_t)i*b + 3] = 0x10 | (x[(size_t)i*b + 3] & 3); } /* finite d */ \
        check<T>(#KIND, dequantize_row_##KIND, x.data(), 4096, "random"); }
    EACH(RANDOM)
#define MODEL(T, KIND) for (int i = 0, n = 0; f && i < f->nt && n < 3; ++i) if (f->t[i].type == T) { ++n; const size_t k = f->t[i].size/gl_low_bytes(T); check<T>(#KIND, dequantize_row_##KIND, f->t[i].data, k < 65536 ? k : 65536, f->t[i].name); }
    EACH(MODEL)
    glf_close(f);
    return bad != 0;
}
