// Random keys, values and queries for the attention of the prompts on Radeon, and what comes out in double precision: for
// tests/test_amd_kernels.cpp (on the processor) and tests/amd_probe.cu (on a card).  After tests/amd_experts.h.
#pragma once
namespace qwen4_cuda {
enum { PAIR_FIRST = 1u << 30, PAIR_SECOND = 1u << 31, PAIR_AT = PAIR_FIRST - 1 };      // of ds4_qwen4_cuda.cuh
static __device__ __forceinline__ float sigmoid(float x) { return 1.0f/(1.0f + expf(-x)); }
#include "rocm/qwen4_attention_amd.cuh"
}
static inline float half_value(uint16_t h) { _Float16 f; memcpy(&f, &h, 2); return (float)f; }
static inline uint16_t value_half(float v) { const _Float16 f = (_Float16)v; uint16_t h; memcpy(&h, &f, 2); return h; }
static inline float some(float most) { return ((int)(rnd() % 20001) - 10000)*1e-4f*most; }

struct attention_case {
    enum { D = 256, LINE = 272 };
    unsigned T, H, Hkv, pos0, stride, pairs; bool sparse; float scale = 1.0f/16;
    std::vector<float> q, gate, want; std::vector<uint8_t> k, v; std::vector<unsigned> list, counts;
    static void lines(std::vector<uint8_t> &to, size_t n) {
        to.resize(n*LINE);
        for (size_t i = 0; i < n; ++i) { uint8_t *p = &to[i*LINE]; for (int s = 0; s < 8; ++s) { const uint16_t h = value_half((1 + rnd() % 64)*2e-4f); memcpy(p + 2*s, &h, 2); } for (int d = 0; d < D; ++d) p[16 + d] = (uint8_t)(int8_t)((int)(rnd() % 255) - 127); }
    }
    static float number(const std::vector<uint8_t> &m, size_t line, int d) { uint16_t h; memcpy(&h, &m[line*LINE + d/32*2], 2); return half_value(value_half(half_value(h)*(float)(int8_t)m[line*LINE + 16 + d])); }
    attention_case(unsigned T, unsigned H, unsigned Hkv, unsigned pos0, bool sparse) : T(T), H(H), Hkv(Hkv), pos0(pos0), stride(pos0 + T), pairs(((pos0 & 1) + T + 1)/2), sparse(sparse) {
        const unsigned P = pos0 + T; q.resize((size_t)T*H*D); gate.resize(q.size()); want.resize(q.size()); lines(k, (size_t)P*Hkv); lines(v, (size_t)P*Hkv);
        for (auto &f : q) f = some(6.0f); for (auto &f : gate) f = some(3.0f);
        std::vector<uint8_t> reads((size_t)T*P); list.assign((size_t)pairs*2*stride, 0); counts.assign(pairs, 0);
        for (unsigned t = 0; t < T; ++t) for (unsigned p = 0; p <= pos0 + t; ++p) reads[(size_t)t*P + p] = !sparse || rnd() % 5 < 3 || p == pos0 + t;
        for (unsigned b = 0; b < pairs; ++b) for (unsigned p = 0; p < P; ++p) {
            unsigned who = 0; for (int i = 0; i < 2; ++i) { const int t = (int)(2*b + i) - (int)(pos0 & 1); if (t >= 0 && t < (int)T && reads[(size_t)t*P + p]) who |= i ? (unsigned)qwen4_cuda::PAIR_SECOND : (unsigned)qwen4_cuda::PAIR_FIRST; }
            if (who) list[(size_t)b*2*stride + counts[b]++] = p | who;
        }
        std::vector<float> kf(k.size()/LINE*D), vf(kf.size()); for (size_t i = 0; i < k.size()/LINE; ++i) for (int d = 0; d < D; ++d) { kf[i*D + d] = number(k, i, d); vf[i*D + d] = number(v, i, d); }
        std::vector<double> s(P);
        for (unsigned t = 0; t < T; ++t) for (unsigned h = 0; h < H; ++h) {
            const float *const x = &q[((size_t)t*H + h)*D]; const unsigned kh = h/(H/Hkv); double top = -1e300, all = 0, o[D] = {};
            for (unsigned p = 0; p <= pos0 + t; ++p) if (reads[(size_t)t*P + p]) { double a = 0; const float *const y = &kf[((size_t)p*Hkv + kh)*D]; for (int d = 0; d < D; ++d) a += (double)(x[d]*scale)*y[d]; s[p] = a; top = std::max(top, a); }
            for (unsigned p = 0; p <= pos0 + t; ++p) if (reads[(size_t)t*P + p]) { const double w = exp(s[p] - top); const float *const y = &vf[((size_t)p*Hkv + kh)*D]; all += w; for (int d = 0; d < D; ++d) o[d] += w*y[d]; }
            for (int d = 0; d < D; ++d) want[((size_t)t*H + h)*D + d] = (float)(o[d]/all/(1 + exp(-(double)gate[((size_t)t*H + h)*D + d])));
        }
    }
    double far(const float *out) const { double top = 0, f = 0; for (size_t i = 0; i < want.size(); ++i) { top = std::max(top, fabs((double)want[i])); const double e = fabs((double)out[i] - want[i]); f = std::max(f, e == e ? e : 1e30); } return f/top; }
    std::string name(bool low) const { return "attention of " + std::to_string(T) + " tokens after " + std::to_string(pos0) + ", " + std::to_string(H/Hkv) + " heads a key" + (sparse ? ", chosen keys" : "") + (low ? "" : ", one half"); }
};
struct index_case {
    enum { D = 128 };
    unsigned T, N, H, pos0, ratio; std::vector<float> q, want; std::vector<uint16_t> k;
    index_case(unsigned T, unsigned N, unsigned H, unsigned pos0, unsigned ratio) : T(T), N(N), H(H), pos0(pos0), ratio(ratio) {
        q.resize((size_t)T*H*D); k.resize((size_t)N*D); want.resize((size_t)T*N); for (auto &f : q) f = some(4.0f); for (auto &h : k) h = value_half(some(0.3f));
        std::vector<float> kf(k.size()); for (size_t i = 0; i < k.size(); ++i) kf[i] = half_value(k[i]);
        for (unsigned t = 0; t < T; ++t) for (unsigned b = 0; b < N; ++b) { double s = 0; for (unsigned h = 0; h < H; ++h) { double a = 0; for (int d = 0; d < D; ++d) a += (double)q[((size_t)t*H + h)*D + d]*kf[(size_t)b*D + d]; s += std::max(a, 0.0); } want[(size_t)t*N + b] = b >= (pos0 + t + 1)/ratio ? -3e38f : (float)s; }
    }
    double far(const float *out) const { double top = 0, f = 0; for (size_t i = 0; i < want.size(); ++i) { if (want[i] < -1e38f) { if (out[i] != want[i]) return 1e30; continue; } top = std::max(top, fabs((double)want[i])); const double e = fabs((double)out[i] - want[i]); f = std::max(f, e == e ? e : 1e30); } return top > 0 ? f/top : 0; }
};
