// What a Radeon does with the kernels of NemoChonk that Qwen4 does not have.  No model.  One part a run:
//   experts    late experts in launches of their own: the same bits as all at once, and near the product in double precision
//   keys       the keys chosen from the scores of the matrix instructions are those of the FP32 scores
//   attention  a prompt, and decoded tokens by parts, against double precision; a token alone or with others: the same bits
//   streams    m5iq_experts_late as the engine calls it: copies on a stream of their own, events, places used again, nothing waited for by the
//              processor.  The bits of all at once, 48 times for each shape
//   blocks     the speed of a decoded pass (argument: GB/s that a kernel reads)
// Returns 2 when a result is wrong, 1 when something could not run.  Compiled with -I of a directory that has tests/nemo_cut.cuh:
//   python3 tests/test_amd_kernels.py --cut DIR/tests/nemo_cut.cuh      and linked with cuda/mistral5/iq.rocm.o
#include "cuda/qwen4/qx.cuh"
#include "cuda/mistral5/iq_half.cuh"
#include "rocm/ds4_amd_tiles.cuh"
#include "tests/amd_experts.h"
#include <algorithm>
#include <chrono>
#include <unistd.h>
#include "cuda/mistral5/iq.h"
#define CK(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { printf("nemo probe:%d %s\n", __LINE__, hipGetErrorString(e_)); fflush(stdout); _exit(1); } } while (0)
static float some(float most) { return ((int)(rnd() % 2001) - 1000)*1e-3f*most; }
// memory of the processor that the card reads and writes: slow, and only for the results
template <class T> struct both {
    T *p = nullptr; size_t n;
    explicit both(size_t k) : n(k) { CK(hipHostMalloc((void **)&p, k*sizeof(T) + 256, hipHostMallocMapped | hipHostMallocCoherent)); memset((void *)p, 0, k*sizeof(T) + 256); }
    both(const both &) = delete; ~both() { hipHostFree(p); }
    T &operator[](size_t i) { return p[i]; } const T &operator[](size_t i) const { return p[i]; }
};
#define RUN(g, threads, lds, kernel, ...) do { static_assert((lds) <= 65536, "the memory of a block"); CK(hipDeviceSynchronize()); \
    (kernel)<<<g, threads, lds>>>(__VA_ARGS__); CK(hipGetLastError()); CK(hipDeviceSynchronize()); } while (0)
static float longest_key(bool clear);
#define NEMO_TILES 1
#include "tests/amd_nemo.h"
static float longest_key(bool clear) {
    float v = 0; if (clear) CK(hipMemcpyToSymbol(HIP_SYMBOL(m5_gpu::g_dsa_norm), &v, 4)); else CK(hipMemcpyFromSymbol(&v, HIP_SYMBOL(m5_gpu::g_dsa_norm), 4)); return v;
}

// 8 experts of one token, or of four, or 40 experts: the weights change all the time, over 1 GiB of the card
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class T> static T *card(size_t n) { T *p; CK(hipMalloc((void **)&p, n*sizeof(T))); return p; }
static uint8_t *up_weights, *dn_weights;               // one pair for all the formats, 1 GiB in all
template <int TY> static void speed(const char *name, double read) {
    enum { K = 40, FF = IQ_FE, LD = IQ_LD }; const auto whole = [](size_t b) { return (b + M5R_UNIT - 1)/M5R_UNIT*M5R_UNIT; };
    const size_t up = whole((size_t)FF*(LD/256)*m5r_block_bytes(TY)), dn = whole((size_t)LD*(FF/256)*m5r_block_bytes(TY)); const int n = (int)((1ull << 29)/std::max(up, dn));
    uint8_t *&pu = up_weights, *&pd = dn_weights; if (!pu) { pu = card<uint8_t>(1ull << 29); pd = card<uint8_t>(1ull << 29); std::vector<uint32_t> r(1 << 22); for (auto &v : r) v = rnd(); for (size_t at = 0; at < 1ull << 29; at += 1 << 24) { CK(hipMemcpy(pu + at, r.data(), 1 << 24, hipMemcpyHostToDevice)); CK(hipMemcpy(pd + at, r.data(), 1 << 24, hipMemcpyHostToDevice)); } }
    struct table { m5iq::jobs h; m5iq::job more[4*K - 1]; int col[4*K]; }; std::vector<table> t(16); table *const T = card<table>(16);
    int8_t *const q = card<int8_t>(4*LD), *const h = card<int8_t>((size_t)4*K*FF); float2 *const s = card<float2>(4*LD/32), *const hs = card<float2>((size_t)4*K*FF/32); float *const o = card<float>((size_t)4*K*LD);
    CK(hipMemset(q, 3, 4*LD)); CK(hipMemset(s, 0, 4*LD/32*sizeof(float2)));
    double gbs[3];
    for (int k = 0; k < 3; ++k) {
        const int e = k == 2 ? K : 8, c = k == 1 ? 4 : 1; int at = 0;
        for (auto &w : t) { memset((void *)&w, 0, sizeof w); w.h.n = e; for (int i = 0; i < e; ++i) { w.h.j[i] = {(int)(at*up/M5R_UNIT), (int)(at*dn/M5R_UNIT), c, i*c}; at = (at + 7919) % n; for (int x = 0; x < c; ++x) ((int *)&w.h.j[4*K])[i*c + x] = x*K + i; } }
        CK(hipMemcpy(T, t.data(), sizeof(table)*16, hipMemcpyHostToDevice)); std::vector<double> v;
        for (int r = 0; r < 12; ++r) { const double a = now(); for (int i = 0; i < 160; ++i) { table *const w = T + i % 16;
            if (k == 1) { m5iq::expert_up<TY, 4><<<dim3(FF/256, e), 256>>>(&w->h, 4*K, (const char *)pu, q, s, h, hs, K, 0.0f, (const volatile int *)0); m5iq::expert_down<TY, 4><<<dim3(LD/32, e), 256>>>(&w->h, 4*K, (const char *)pd, h, hs, o, (const volatile int *)0); }
            else { m5iq::expert_up<TY, 1><<<dim3(FF/256, e), 256>>>(&w->h, 4*K, (const char *)pu, q, s, h, hs, K, 0.0f, (const volatile int *)0); m5iq::expert_down<TY, 1><<<dim3(LD/32, e), 256>>>(&w->h, 4*K, (const char *)pd, h, hs, o, (const volatile int *)0); } }
            CK(hipDeviceSynchronize()); if (r > 1) v.push_back((now() - a)/160); }
        CK(hipGetLastError()); std::sort(v.begin(), v.end()); gbs[k] = e*(double)(FF*(LD/256) + LD*(FF/256))*m5r_block_bytes(TY)/v[v.size()/2]/1e9;
    }
    printf("NEMO type %2d %-8s 8 experts %7.1f GB/s, 8 experts for 4 tokens %7.1f, 40 experts %7.1f", TY, name, gbs[0], gbs[1], gbs[2]);
    if (read > 0) printf(", %3.0f %% of memory%s", 100*gbs[2]/read, gbs[2] < 0.35*read ? " DIAGNOSE" : gbs[2] < 0.5*read ? " UNDER 50" : ""); puts(""); fflush(stdout);
    for (void *p : {(void *)T, (void *)q, (void *)h, (void *)s, (void *)hs, (void *)o}) hipFree(p);
}

// The place of every other expert is written again and again by a stream of copies while the stream of the launches uses the others.  What
// was there before is another expert: a launch that does not wait for its copy, or a copy that does not wait for the launches before, changes the bits.
template <int TY> static void streams(const char *name, int T) {
    enum { K = 8, N = 8, SETS = 3, FF = IQ_FE, LD = IQ_LD, ROUNDS = 48 }; const auto whole = [](size_t b) { return (b + M5R_UNIT - 1)/M5R_UNIT*M5R_UNIT; };
    const size_t up = whole((size_t)FF*(LD/256)*m5r_block_bytes(TY)), dn = whole((size_t)LD*(FF/256)*m5r_block_bytes(TY));
    both<uint8_t> hu(SETS*N*up), hd(SETS*N*dn); for (int i = 0; i < SETS*N; ++i) { const matrix a(TY, FF, LD, hu.p + i*up), b(TY, LD, FF, hd.p + i*dn); }
    uint8_t *const pu = card<uint8_t>(N*up), *const pd = card<uint8_t>(N*dn); const int pairs = T*K;
    struct table { m5iq::jobs h; m5iq::job more[N - 1]; int col[4*K]; }; table *const J = card<table>(2);
    { table t[2]; memset((void *)t, 0, sizeof t); for (int l = 0; l < 2; ++l) { t[l].h.n = N; for (int e = 0; e < N; ++e) { t[l].h.j[e] = {(int)(e*up/M5R_UNIT), (int)(e*dn/M5R_UNIT), T | (l && e % 2 ? JOB_LATE : 0), e*T}; for (int x = 0; x < T; ++x) ((int *)&t[l].h.j[N])[e*T + x] = x*K + e; } }
      CK(hipMemcpy(J, t, sizeof t, hipMemcpyHostToDevice)); }
    std::vector<float> x((size_t)T*LD); for (auto &f : x) f = some(0.4f);
    float *const X = card<float>(x.size()), *const O = card<float>((size_t)pairs*LD); CK(hipMemcpy(X, x.data(), x.size()*4, hipMemcpyHostToDevice));
    int8_t *const H = card<int8_t>((size_t)pairs*(FF + FF/4)); both<float> out((size_t)ROUNDS*pairs*LD); std::vector<float> want[SETS];
    hipStream_t go, copies; hipEvent_t up_there, dn_there, used; CK(hipStreamCreate(&go)); CK(hipStreamCreateWithFlags(&copies, hipStreamNonBlocking));
    for (hipEvent_t *e : {&up_there, &dn_there, &used}) CK(hipEventCreateWithFlags(e, hipEventDisableTiming));
    size_t took = 0; if (!m5iq_reserve(64, 10240, &took) || !m5iq_quant_slot(X, 1, T*LD, go)) _exit(1);
    for (int s = 0; s < SETS; ++s) {                       // each set of weights, all there before
        CK(hipStreamSynchronize(go)); CK(hipMemcpy(pu, hu.p + s*N*up, N*up, hipMemcpyHostToDevice)); CK(hipMemcpy(pd, hd.p + s*N*dn, N*dn, hipMemcpyHostToDevice));
        if (!m5iq_experts(J, N, pu, pd, TY, TY, nullptr, H, O, T, K, 0.0f, go, 1)) _exit(1);
        want[s].resize((size_t)pairs*LD); CK(hipStreamSynchronize(go)); CK(hipMemcpy(want[s].data(), O, want[s].size()*4, hipMemcpyDeviceToHost));
    }
    CK(hipMemcpy(pu, hu.p, N*up, hipMemcpyHostToDevice)); CK(hipMemcpy(pd, hd.p, N*dn, hipMemcpyHostToDevice));       // set 0; only the late places change from here on
    CK(hipEventRecord(used, go));
    for (int r = 0; r < ROUNDS; ++r) {
        const int s = (r + 1) % SETS; CK(hipStreamWaitEvent(copies, used, 0));
        for (int e = 1; e < N; e += 2) CK(hipMemcpyAsync(pu + e*up, hu.p + (s*N + e)*up, up, hipMemcpyHostToDevice, copies)); CK(hipEventRecord(up_there, copies));
        for (int e = 1; e < N; e += 2) CK(hipMemcpyAsync(pd + e*dn, hd.p + (s*N + e)*dn, dn, hipMemcpyHostToDevice, copies)); CK(hipEventRecord(dn_there, copies));
        if (!m5iq_experts_late(J + 1, N, pu, pd, TY, TY, H, O, T, K, 0.0f, go, 1, up_there, dn_there)) _exit(1);
        CK(hipEventRecord(used, go)); CK(hipMemcpyAsync(out.p + (size_t)r*pairs*LD, O, (size_t)pairs*LD*4, hipMemcpyDeviceToHost, go));
    }
    CK(hipStreamSynchronize(go)); CK(hipStreamSynchronize(copies)); int bad = 0, first = -1;
    for (int r = 0; r < ROUNDS; ++r) { bool same = true; for (int p = 0; p < pairs; ++p) same = same && !memcmp(out.p + ((size_t)r*pairs + p)*LD, want[p % K % 2 ? (r + 1) % SETS : 0].data() + (size_t)p*LD, LD*4); if (!same) { ++bad; if (first < 0) first = r; } }
    for (void *p : {(void *)pu, (void *)pd, (void *)J, (void *)X, (void *)O, (void *)H}) hipFree(p);
    verdict(!bad, std::string("late copies on real streams, ") + name + ", " + std::to_string(T) + (T > 1 ? " tokens" : " token") + (bad ? ", first " + std::to_string(first) : "") + ": rounds that differ", bad);
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0); const std::string what = argc > 1 ? argv[1] : ""; ggml_init({1 << 20, nullptr, false}); int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || n < 1) { puts("no card that HIP can see"); return 1; }
    const bool matrix = ds4_amd::generation() >= 11; if (!matrix) puts("no matrix instruction on this card: the scalar kernels are used");
    if (what == "experts") { nemo_experts<M5R_IQ2_S, 1>("IQ2_S"); nemo_experts<M5R_IQ2_XXS, 2>("IQ2_XXS"); nemo_experts<M5R_IQ2_S, 4>("IQ2_S"); nemo_experts<M5R_IQ2_XXS, 4>("IQ2_XXS"); nemo_experts<M5R_IQ1_M, 1>("IQ1_M"); nemo_experts<M5R_IQ3_XXS, 4>("IQ3_XXS"); }
    else if (what == "keys") { nemo_keys(40, 9000, 2048, false, matrix); nemo_keys(35, 700, 720, false, matrix); nemo_keys(2, 21000, 2048, true, matrix); }
    else if (what == "attention") { if (matrix) { nemo_attention<uint8_t>("e4m3", 4, 1500, 512, 1e-4f); nemo_attention<int8_t>("int8", 4, 70, 2048, 2e-4f); nemo_attention<__half>("halves", 3, 1100, 2048, 1); nemo_attention<float>("floats", 2, 600, 300, 1); } }
    else if (what == "streams") { for (int T : {1, 2, 4}) { streams<M5R_IQ2_XXS>("IQ2_XXS", T); streams<M5R_IQ2_S>("IQ2_S", T); } }
    else if (what == "blocks") { const double read = argc > 2 ? atof(argv[2]) : 0; speed<M5R_IQ2_XXS>("IQ2_XXS", read); speed<M5R_IQ2_XS>("IQ2_XS", read); speed<M5R_IQ2_S>("IQ2_S", read); speed<M5R_IQ1_M>("IQ1_M", read); speed<M5R_IQ3_XXS>("IQ3_XXS", read); }
    else { fprintf(stderr, "usage: %s experts|keys|attention|streams|blocks [GB/s]\n", argv[0]); return 1; }
    printf("sum %016llx\n", (unsigned long long)sum); if (failed) printf("%d FAILED\n", failed); else puts("all good");
    fflush(stdout); _exit(failed ? 2 : 0);
}
