// The attention of NemoChonk, the choice of its keys and its late experts on Radeon, on the processor: parts nemo_attention, nemo_keys
// and nemo_experts of tests/test_amd_kernels.cpp.  After tests/amd_attention.h.  tests/nemo_cut.cuh is cut by the script out of
// ds4_mistral5_cuda.cuh: how a line of keys is read, and the kernel that puts the parts of a token together.
// tests/amd_nemo_probe.cu does the same on a card: it defines RUN, both<T> (memory of the processor and of the card) and longest_key().
#pragma once
#include "cuda/mistral5/dsa.cuh"
#include "cuda/mistral5/dsa_half.cuh"
namespace m5_gpu {
#include "tests/nemo_cut.cuh"
#include "rocm/m5_attention_amd.cuh"
}
#ifndef RUN
template <class T> using both = room<T>;
#define RUN(g, threads, lds, kernel, ...) do { gridDim = g; grid(gridDim, threads, [&] { (kernel)(__VA_ARGS__); }); gridDim = dim3(1, 1, 1); } while (0)
static float longest_key(bool clear) { if (clear) m5_gpu::g_dsa_norm = 0.0f; return m5_gpu::g_dsa_norm; }
#define NEMO_TILES DS4_AMD_TILES
#endif
static float bell() { float s = 0; for (int i = 0; i < 6; ++i) s += (float)(rnd() % 4001) - 2000; return s*2.5e-4f; }
// the numbers of the kernels, written again for the processor: a byte e4m3, a float in the order of the integers, a line of keys
static float of_byte(uint8_t b) { const uint16_t u = (uint16_t)((b & 0x80u) << 8 | (b & 0x7fu) << 7); __half h; memcpy((void *)&h, &u, 2); return __half2float(h); }
static uint32_t in_order(float f) { uint32_t u; memcpy(&u, &f, 4); return u ^ (u >> 31 ? 0xffffffffu : 0x80000000u); }
template <typename KVT> static uint32_t line_of() { return sizeof(KVT) == 1 ? 260u : 256u; }
static uint8_t small_float() { uint32_t r; do r = rnd(); while ((r & 0x7f) == 0x7f); return (uint8_t)r; }

// ---- the choice of the keys -----------------------------------------------------------------------
struct keys_case {
    unsigned T, pos0, top; size_t n, stride; both<float> q, w; both<uint8_t> k; std::vector<float> want; std::vector<int32_t> sel;
    // equal: only 5 different keys, so that thousands of scores are equal
    keys_case(unsigned T, unsigned pos0, unsigned top, bool equal) : T(T), pos0(pos0), top(top), n(pos0 + T), stride(pos0 + T + 3), q((size_t)T*512), w((size_t)T*4), k(n*132), want((size_t)T*stride), sel((size_t)T*top) {
        for (size_t i = 0; i < q.n; ++i) q[i] = bell()*3; for (size_t i = 0; i < w.n; ++i) w[i] = 0.1f + (rnd() % 1000)*1e-3f;
        for (size_t j = 0; j < n; ++j) {
            uint8_t *const p = &k[j*132]; const float s = (1 + rnd() % 50)*1e-4f;
            if (equal && j >= 5) { memcpy(p, &k[(j % 5)*132], 132); continue; }
            for (int d = 0; d < 128; ++d) p[d] = small_float(); memcpy(p + 128, &s, 4);
        }
        for (unsigned t = 0; t < T; ++t) {
            std::vector<uint32_t> o; const unsigned len = pos0 + t + 1;
            for (unsigned j = 0; j < len; ++j) { const float s = one(t, j); want[t*stride + j] = s; o.push_back(in_order(s)); }
            if (len <= top) continue;
            std::vector<uint32_t> d(o); std::nth_element(d.begin(), d.begin() + top - 1, d.end(), std::greater<uint32_t>()); const uint32_t at = d[top - 1];
            unsigned c = 0; for (int eq = 0; eq < 2; ++eq) for (unsigned j = 0; j < len && c < top; ++j) if (eq ? o[j] == at : o[j] > at) sel[t*top + c++] = (int32_t)j;
        }
    }
    float one(unsigned t, unsigned j) const {                // the order of the additions of the FP32 kernels
        float s = 0;
        for (int h = 0; h < 4; ++h) { float a = 0; for (int c = 0; c < 32; ++c) { const uint8_t *const b = k.p + (size_t)j*132; float z; memcpy(&z, b + 128, 4); z *= 256.0f; const struct { float x, y, z, w; } y = {of_byte(b[4*c])*z, of_byte(b[4*c + 1])*z, of_byte(b[4*c + 2])*z, of_byte(b[4*c + 3])*z}; const float *const x = q.p + (size_t)t*512 + h*128 + 4*c; a = fmaf(x[0], y.x, a); a = fmaf(x[1], y.y, a); a = fmaf(x[2], y.z, a); a = fmaf(x[3], y.w, a); } if (a > 0) s = fmaf(w.p[t*4 + h], a, s); }
        return s;
    }
    std::string name() const { return std::to_string(top) + " of " + std::to_string(n) + " keys"; }
};
static void nemo_keys(unsigned T, unsigned pos0, unsigned top, bool equal, bool matrix = true) {
    const keys_case c(T, pos0, top, equal); const size_t cells = T*c.stride;
    const auto same = [&](const both<int32_t> &s) { return !memcmp(s.p, c.sel.data(), c.sel.size()*4); };
    const auto fill_ = [](auto &m, auto v) { for (size_t i = 0; i < m.n; ++i) m[i] = v; };
    both<float> wide(cells); fill_(wide, -7.0f);
    RUN(dim3(3, (T + M5_DSA_WT - 1)/M5_DSA_WT), 256, M5_DSA_WIDE_SMEM, m5_gpu::dsa_scores_wide_kernel<1>, wide.p, c.q.p, c.w.p, c.k.p, T, pos0, top, (uint32_t)c.stride);
    size_t bad = 0; for (unsigned t = 0; t < T; ++t) if (pos0 + t + 1 > top) for (unsigned j = 0; j <= pos0 + t; ++j) bad += memcmp(&wide[t*c.stride + j], &c.want[t*c.stride + j], 4) != 0;
    verdict(!bad, "FP32 scores, " + c.name() + ": different", (double)bad);
    both<int32_t> s(c.sel.size());
    RUN(dim3(T), 1024, 0, m5_gpu::dsa_topk_big_kernel, s.p, wide.p, T, pos0, nullptr, top, (uint32_t)c.stride);
    verdict(same(s), "  chosen by radix", same(s)); fill_(s, 0);
    RUN(dim3(T), 1024, M5_DSA_PICK_SMEM, m5_gpu::dsa_pick_kernel, s.p, wide.p, T, pos0, top, (uint32_t)c.stride);
    verdict(same(s), "  chosen in two reads", same(s));
#if NEMO_TILES
    if (matrix) {
    fill_(s, 0);
    longest_key(true); RUN(dim3(2), 256, 0, m5_gpu::dsa_norm_kernel, c.k.p, (uint32_t)c.n); const float longest = longest_key(false);
    both<float> half(cells); fill_(half, -7.0f);
    RUN(dim3(3, (T + M5_DSH_T - 1)/M5_DSH_T), 256, M5_DSH_SMEM, m5_gpu::dsa_scores_half_kernel, half.p, c.q.p, c.w.p, c.k.p, T, pos0, (uint32_t)c.stride);
    double worst = 0;                                        // in the bound that dsa_near_kernel relies on
    for (unsigned t = 0; t < T; ++t) {
        double b = 0; for (int h = 0; h < 4; ++h) { double x = 0; for (int d = 0; d < 128; ++d) { const double v = c.q.p[t*512 + h*128 + d]; x += v*v; } b += sqrt(x)*fabs(c.w.p[t*4 + h])*longest*5.6e-4; }
        for (unsigned j = 0; j <= pos0 + t; ++j) { const double e = fabs((double)half[t*c.stride + j] - c.want[t*c.stride + j])/b; worst = fmax(worst, e == e ? e : 1e30); }
    }
    verdict(worst < 1, "  scores by tiles, error in its bound", worst);
    const std::vector<float> was(half.p, half.p + cells);
    RUN(dim3(T), 1024, M5_NEAR_SMEM, m5_gpu::dsa_near_kernel, s.p, half.p, c.q.p, c.w.p, c.k.p, T, pos0, top, (uint32_t)c.stride);
    unsigned again = 0; for (unsigned t = 0; t < T; ++t) again += pos0 + t + 1 > top && memcmp(&was[t*c.stride], &half[t*c.stride], (pos0 + t + 1)*4) != 0;
    verdict(same(s), "  chosen from the tiles, " + std::to_string(again) + " tokens scored again", same(s));
    verdict(equal ? again == T : !again, equal ? "  equal scores take the slow way" : "  none takes the slow way", again);
    }
#endif
    add(s.p, s.n*4);
}

// ---- the attention --------------------------------------------------------------------------------
#if NEMO_TILES
static float packed(const uint8_t *p, int d) { return of_byte(p[d])*256.0f; }
static float packed(const int8_t *p, int d) { return p[d]; }
static float packed(const __half *p, int d) { return __half2float(p[d]); }
static float packed(const float *p, int d) { return p[d]; }
static void put(uint8_t *p, float) { *p = small_float(); }
static void put(int8_t *p, float) { *p = (int8_t)((int)(rnd() % 255) - 127); }
static void put(__half *p, float most) { *p = __float2half_rn(some(most)); }
static void put(float *p, float most) { *p = some(most); }
template <typename KVT> static void lines(both<KVT> &to, size_t n, float most, float unit) {
    const uint32_t row = line_of<KVT>();
    for (size_t i = 0; i < n; ++i) { for (int d = 0; d < 256; ++d) put(&to[i*row + d], most); if (row > 256) { const float s = unit*(1 + rnd() % 8); memcpy((void *)&to[i*row + 256], &s, 4); } }
}
template <typename KVT> static void nemo_attention(const char *name, unsigned T, unsigned pos0, unsigned top, float unit) {
    enum { H = 16, D = 256 };
    const unsigned P = pos0 + T; const uint32_t row = line_of<KVT>(); const bool packs = row > D;
    both<KVT> k((size_t)P*row), v((size_t)P*row); lines(k, P, 0.4f, unit); lines(v, P, 3.0f, unit*8);
    both<float> q((size_t)T*H*D); for (size_t i = 0; i < q.n; ++i) q[i] = bell()*4;
    both<int32_t> sel((size_t)T*top);
    for (unsigned t = 0; t < T; ++t) if (pos0 + t + 1 > top) { std::vector<int32_t> all(pos0 + t + 1); for (size_t i = 0; i < all.size(); ++i) all[i] = (int32_t)i; for (unsigned i = 0; i < top; ++i) std::swap(all[i], all[i + rnd() % (all.size() - i)]); std::sort(all.begin(), all.begin() + top); memcpy(&sel[(size_t)t*top], all.data(), top*4); }
    std::vector<float> want(q.n); both<float> whole(q.n), parts(q.n), alone(q.n); for (size_t i = 0; i < q.n; ++i) whole[i] = parts[i] = 1e9f;
    const auto scale = [&](const both<KVT> &m, size_t p) { float s = 1; if (packs) memcpy(&s, (const void *)&m.p[p*row + D], 4); return s; };
    double top_v = 0;
    for (unsigned t = 0; t < T; ++t) for (unsigned h = 0; h < H; ++h) {
        const unsigned len = pos0 + t + 1, n = len > top ? top : len; const float *const x = &q[((size_t)t*H + h)*D]; std::vector<double> s(n); double most = -1e300, all = 0, o[D] = {};
        for (unsigned i = 0; i < n; ++i) { const unsigned p = len > top ? sel[(size_t)t*top + i] : i; double a = 0; for (int d = 0; d < D; ++d) a += (double)x[d]*packed(k.p + (size_t)p*row, d); s[i] = a*scale(k, p)/16; most = std::max(most, s[i]); }
        for (unsigned i = 0; i < n; ++i) { const unsigned p = len > top ? sel[(size_t)t*top + i] : i; const double e = exp(s[i] - most), g = e*scale(v, p); all += e; for (int d = 0; d < D; ++d) o[d] += g*packed(v.p + (size_t)p*row, d); }
        for (int d = 0; d < D; ++d) { want[((size_t)t*H + h)*D + d] = (float)(o[d]/all); top_v = fmax(top_v, fabs(o[d]/all)); }
    }
    const auto far = [&](const both<float> &o) { double f = 0; for (size_t i = 0; i < o.n; ++i) { const double e = fabs((double)o.p[i] - want[i]); f = fmax(f, e == e ? e : 1e30); } return f/top_v; };
    RUN(dim3(T), 128, 0, m5_gpu::attn_mqa_prefill_tc_kernel<KVT>, whole.p, q.p, k.p, v.p, sel.p, T, pos0, nullptr, top);
    // T tokens together, then each alone: a draft is checked with the bits of the plain decoding
    const auto decode = [&](float *out, unsigned n, unsigned from) {
        both<float> po((size_t)n*M5_ATTN_DEC_SPLIT*H*D), ml((size_t)n*M5_ATTN_DEC_SPLIT*H*2); both<uint32_t> at(1); at[0] = pos0 + from;
        for (size_t i = 0; i < po.n; ++i) po[i] = NAN; for (size_t i = 0; i < ml.n; ++i) ml[i] = NAN;
        RUN(dim3(M5_ATTN_DEC_SPLIT, n), 128, 0, m5_gpu::attn_mqa_dec_splitk_tc_kernel<KVT>, po.p, ml.p, q.p + (size_t)from*H*D, k.p, v.p, sel.p + (size_t)from*top, n, 0, at.p, top);
        RUN(dim3(H, n), 256, 0, m5_gpu::attn_mqa_dec_reduce_kernel, out, po.p, ml.p, n);
    };
    decode(parts.p, T, 0);
    for (unsigned t = 0; t < T; ++t) decode(alone.p + (size_t)t*H*D, 1, t);
    const std::string w = std::string(name) + ", " + std::to_string(P) + " keys" + (P > top ? ", " + std::to_string(top) + " chosen" : "");
    double e = far(whole); verdict(e < 2e-3, "prompt " + w, e); e = far(parts); verdict(e < 2e-3, "decode " + w, e);
    const bool same = !memcmp(alone.p, parts.p, alone.n*4); verdict(same, "  alone or together", same);
    add(whole.p, whole.n*4); add(parts.p, parts.n*4);
}
#endif

// ---- the experts of a decoded pass, all at once, or those already there and then the late ones ----
template <int TY, int NC> static void nemo_experts(const char *name) {
    enum { K = 5, N = 6, FF = IQ_FE, LD = IQ_LD, PAIRS = NC*K, MAX = PAIRS };
    const auto whole = [](size_t b) { return (b + M5R_UNIT - 1)/M5R_UNIT*M5R_UNIT; };
    const size_t up = whole((size_t)FF*(LD/256)*m5r_block_bytes(TY)), dn = whole((size_t)LD*(FF/256)*m5r_block_bytes(TY));
    both<uint8_t> pu(N*up), pd(N*dn); std::vector<matrix> m; m.reserve(2*N);
    for (int i = 0; i < N; ++i) { m.emplace_back(TY, FF, LD, pu.p + i*up); m.emplace_back(TY, LD, FF, pd.p + i*dn); }
    std::vector<float> x((size_t)NC*LD); for (auto &f : x) f = some(0.4f);
    both<int8_t> q(x.size()); both<float2> s(x.size()/32); to8(x.data(), q.p, s.p, x.size());
    // the pair p has the expert p % N: never twice the same for a token
    struct table { m5iq::jobs h; m5iq::job more[MAX - 1]; int col[PAIRS]; };
    const auto list = [&](table &t, bool late) {
        memset((void *)&t, 0, sizeof t); int at = 0; int *const col = (int *)&t.h.j[MAX];
        for (int e = 0; e < N && e < PAIRS; ++e) { m5iq::job j = {(int)(e*up/M5R_UNIT), (int)(e*dn/M5R_UNIT), 0, at}; for (int p = e; p < PAIRS; p += N) { col[at++] = p; ++j.cnt; } if (late && e % 2) j.cnt += JOB_LATE; t.h.j[t.h.n++] = j; }
    };
    both<int8_t> h0((size_t)PAIRS*FF), h1((size_t)PAIRS*FF); both<float2> s0((size_t)PAIRS*FF/32), s1((size_t)PAIRS*FF/32); both<float> o0((size_t)PAIRS*LD), o1((size_t)PAIRS*LD);
    for (size_t i = 0; i < o0.n; ++i) o0[i] = o1[i] = 1e9f;
    const auto ups = [&](const table &t, uintptr_t turn, both<int8_t> &h, both<float2> &hs) { RUN(dim3(FF/256, MAX), 256, 0, (m5iq::expert_up<TY, NC>), &t.h, MAX, (const char *)pu.p, q.p, s.p, h.p, hs.p, K, 0.0f, (const volatile int *)turn); };
    const auto downs = [&](const table &t, uintptr_t turn, both<int8_t> &h, both<float2> &hs, both<float> &o) { RUN(dim3(LD/32, MAX), 256, 0, (m5iq::expert_down<TY, NC>), &t.h, MAX, (const char *)pd.p, h.p, hs.p, o.p, (const volatile int *)turn); };
    both<table> tables(2); table &all = tables[0], &waits = tables[1]; list(all, false); list(waits, true);
    ups(all, 0, h0, s0); downs(all, 0, h0, s0, o0);
    // the launches of m5iq_experts_late, with the weights of the late experts wrong until the copy they wait for
    both<uint8_t> hu(pu.n), hd(pd.n); memcpy(hu.p, pu.p, pu.n); memcpy(hd.p, pd.p, pd.n);
    for (int e = 1; e < N; e += 2) { memset(pu.p + e*up, 0x5a, up); memset(pd.p + e*dn, 0x5a, dn); }
    ups(waits, 1, h1, s1); downs(waits, 1, h1, s1, o1); memcpy(pu.p, hu.p, pu.n); ups(waits, 2, h1, s1); memcpy(pd.p, hd.p, pd.n); downs(waits, 2, h1, s1, o1);
    const bool same = !memcmp(h0.p, h1.p, h0.n) && !memcmp(s0.p, s1.p, s0.n*8) && !memcmp(o0.p, o1.p, o0.n*4);
    double steps = 0, err = 0;
    for (int p = 0; p < PAIRS; ++p) {
        const int e = p % N, t = p/K; std::vector<double> a(LD), h(FF); double top = 0, far = 0;
        for (int i = 0; i < LD; ++i) a[i] = (double)q[t*LD + i]*s[(t*LD + i)/32].x;
        for (int r = 0; r < FF; ++r) { double u = 0; for (int i = 0; i < LD; ++i) u += m[2*e].y[(size_t)r*LD + i]*a[i]; u = u > 0 ? u*u : 0; const double d = s0[((size_t)p*FF + r)/32].x; h[r] = h0[(size_t)p*FF + r]*d; if (d != 0 || u != 0) steps = worst_of(steps, fabs(h[r] - u)/d); }
        for (int r = 0; r < LD; ++r) { double b = 0; for (int i = 0; i < FF; ++i) b += m[2*e + 1].y[(size_t)r*FF + i]*h[i]; top = fmax(top, fabs(b)); far = worst_of(far, fabs(b - o0[(size_t)p*LD + r])); }
        err = worst_of(err, far/top);
    }
    add(o0.p, o0.n*4);
    const std::string w = std::string(name) + ", " + std::to_string(NC) + (NC > 1 ? " tokens" : " token");
    verdict(steps < 0.51, w + ": up, steps of int8", steps); verdict(err < 3e-6, w + ": down, relative error", err); verdict(same, "  the late ones after the others", same);
}
