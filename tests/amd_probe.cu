// What a Radeon does with the packed kernels: the first thing to run on a real one.  No model.  One part a run:
//   card     its name, memory, memory left
//   memory   a kernel that only reads 1 GiB (the reference of all that follows), copies on the card, over the bus, and the way there and back
//   tiles    the matrix instructions against plain sums: which results a lane gets
//   weights  every weight of the formats, unpacked by the card, against ggml: equal, not close
//   experts  a decoded pass against double precision; the same bits by blocks of 64, 128 and 256 lanes
//   blocks   the speed of the products of a decoded pass, by format and by block, beside the speed of memory (argument: GB/s)
//   attention  the attention of a prompt and the scores of the indexer against double precision, and their speed
//   ballast  takes the memory of the card but for that many MiB, and waits that many seconds (arguments)
//   prompt   the products by columns: exact enough, how fast, and a sum of the bits, the same with and without matrix instructions
// Returns 2 when a result is wrong, 1 when something could not run.  Compiled three times: plain, -DIQ_LDS_TABLES, -DDS4_AMD_NO_TILES.
#include "cuda/qwen4/qx.cuh"
#include "cuda/mistral5/iq_half.cuh"
namespace qx {
#include "rocm/qx_amd.cuh"
}
#include "tests/amd_experts.h"
#include "tests/amd_attention.h"
#include <climits>
#include <algorithm>
#include <chrono>
#include <unistd.h>
int m5iq_deep_from() { return 0; }
#define CK(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { printf("%s:%d %s\n", "probe", __LINE__, hipGetErrorString(e_)); fflush(stdout); _exit(1); } } while (0)
#if defined(IQ_LDS_TABLES)
#define KIND "tables in the memory of the block"
#elif defined(DS4_AMD_NO_TILES)
#define KIND "dot products only"
#else
#define KIND "as delivered"
#endif
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class T> struct gpu {
    T *p = nullptr; size_t n;
    explicit gpu(size_t k) : n(k) { CK(hipMalloc((void **)&p, k*sizeof(T))); }
    gpu(const T *from, size_t k) : gpu(k) { put(from, k); }
    gpu(const gpu &) = delete; ~gpu() { hipFree(p); }
    void put(const T *from, size_t k) { CK(hipMemcpy(p, from, k*sizeof(T), hipMemcpyHostToDevice)); }
    void get(T *to) const { CK(hipDeviceSynchronize()); CK(hipMemcpy(to, p, n*sizeof(T), hipMemcpyDeviceToHost)); }
    void clear() { CK(hipMemset(p, 0, n*sizeof(T))); }
};
// seconds of one f, the median of several, each long enough for the clock
template <class F> static double timed(F f, double lasts = 0.12, int times = 5) {
    f(); CK(hipDeviceSynchronize()); CK(hipGetLastError());
    int n = 1; double t = 0;
    for (;;) { const double a = now(); for (int i = 0; i < n; ++i) f(); CK(hipDeviceSynchronize()); t = now() - a; if (t > lasts*0.5 || n > 1 << 20) break; n = t > 1e-5 ? (int)(n*std::min(16.0, lasts/t) + 1) : n*16; }
    std::vector<double> v;
    for (int k = 0; k < times; ++k) { const double a = now(); for (int i = 0; i < n; ++i) f(); CK(hipDeviceSynchronize()); v.push_back((now() - a)/n); }
    std::sort(v.begin(), v.end()); return v[v.size()/2];
}

// ---- memory ----
enum { STEP = 256*4, STEPS = 16 };                          // words of 16 bytes a block reads at once, and how many times
static __global__ void fill_words(uint4 *p, int64_t n) { const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x; if (i < n) p[i] = make_uint4((uint32_t)i, (uint32_t)i*3, 7, (uint32_t)(i >> 3)); }
static __global__ void read_only(const uint4 *__restrict__ p, uint32_t *out) {
    const uint4 *w = p + (int64_t)blockIdx.x*STEP*STEPS + threadIdx.x; uint32_t a = 0;
#pragma unroll
    for (int s = 0; s < STEPS; ++s)
#pragma unroll
        for (int k = 0; k < 4; ++k) { const uint4 v = w[s*STEP + k*256]; a += v.x ^ v.y ^ v.z ^ v.w; }
    __shared__ uint32_t part[256]; part[threadIdx.x] = a; __syncthreads();
    if (threadIdx.x == 0) { uint32_t t = 0; for (int i = 0; i < 256; ++i) t += part[i]; atomicAdd(out, t); }
}
static __global__ void copy_words(uint4 *__restrict__ to, const uint4 *__restrict__ p) {
    const int64_t at = (int64_t)blockIdx.x*STEP*STEPS + threadIdx.x;
#pragma unroll 4
    for (int s = 0; s < STEPS*4; ++s) to[at + s*256] = p[at + s*256];
}
static __global__ void flag_it(volatile int *flag, int v) { __threadfence_system(); *flag = v; __threadfence_system(); }
static double read_speed(uint4 *p, size_t words, bool *right) {
    gpu<uint32_t> out(1); out.clear(); uint32_t want = 0, got = 0; const int blocks = (int)(words/(STEP*STEPS)); static uint32_t known = 0; static size_t known_for = 0;
    if (known_for != words) { known = 0; for (size_t i = 0; i < words; ++i) known += (uint32_t)i ^ (uint32_t)i*3 ^ 7 ^ (uint32_t)(i >> 3); known_for = words; }
    want = known; read_only<<<blocks, 256>>>(p, out.p); out.get(&got); if (right) *right = got == want;
    return words*16/timed([&] { read_only<<<blocks, 256>>>(p, out.p); })/1e9;
}
static void memory() {
    const size_t bytes = 1ull << 30, words = bytes/16; gpu<uint4> a(words), b(words); bool right = false;
    fill_words<<<(int)(words/256), 256>>>(a.p, words); CK(hipDeviceSynchronize());
    std::vector<double> r; for (int i = 0; i < 3; ++i) r.push_back(read_speed(a.p, words, &right));
    std::sort(r.begin(), r.end());
    printf("READ_GBS %.1f   (1024 MiB read by the compute units and added up, median of three; lowest %.1f, highest %.1f) %s\n", r[1], r[0], r[2], right ? "ok" : "FAILED"); failed += !right;
    for (size_t m : {4, 32, 128, 512}) { const size_t w = m*1048576/16; bool ok = false; const double s = read_speed(a.p, w, &ok); printf("read again %4zu MiB: %.1f GB/s%s\n", m, s, ok ? "" : " FAILED"); failed += !ok; }
    printf("copy by a kernel: %.1f GB/s read and as much written\n", bytes/timed([&] { copy_words<<<(int)(words/(STEP*STEPS)), 256>>>(b.p, a.p); })/1e9);
    printf("copy by hipMemcpyAsync on the card: %.1f GB/s\n", bytes/timed([&] { CK(hipMemcpyAsync(b.p, a.p, bytes, hipMemcpyDeviceToDevice, 0)); })/1e9);
    const size_t part = 512ull << 20; void *h = nullptr; CK(hipHostMalloc(&h, part, 0)); memset(h, 1, part);
    printf("RAM to the card, locked memory, 512 MiB: %.2f GB/s\n", part/timed([&] { CK(hipMemcpyAsync(b.p, h, part, hipMemcpyHostToDevice, 0)); }, 0.3, 3)/1e9);
    printf("card to RAM, locked memory, 512 MiB: %.2f GB/s\n", part/timed([&] { CK(hipMemcpyAsync(h, b.p, part, hipMemcpyDeviceToHost, 0)); }, 0.3, 3)/1e9);
    const size_t one = 1200000;                              // an expert of Qwen4, as they come from RAM
    printf("RAM to the card, 32 pieces of 1.2 MB: %.2f GB/s\n", 32*one/timed([&] { for (int i = 0; i < 32; ++i) CK(hipMemcpyAsync((char *)b.p + i*one, (char *)h + i*one, one, hipMemcpyHostToDevice, 0)); }, 0.1, 5)/1e9);
    std::vector<char> plain(part/4, 1); printf("RAM to the card, ordinary memory, 128 MiB: %.2f GB/s\n", plain.size()/timed([&] { CK(hipMemcpy(b.p, plain.data(), plain.size(), hipMemcpyHostToDevice)); }, 0.2, 3)/1e9);
    CK(hipHostFree(h));
    int *flag = nullptr; CK(hipHostMalloc((void **)&flag, 4096, hipHostMallocMapped | hipHostMallocCoherent)); *flag = 0; std::vector<double> v; bool lost = false;
    for (int i = 1; i <= 2000 && !lost; ++i) { const double t = now(); flag_it<<<1, 32>>>(flag, i); while (__atomic_load_n(flag, __ATOMIC_ACQUIRE) != i) if (now() - t > 2) { lost = true; break; } v.push_back(now() - t); }
    std::sort(v.begin(), v.end());
    if (lost) { printf("a flag written by a kernel is not seen by the processor before the end of the kernel: FAILED\n"); ++failed; }
    else printf("launch, and the processor sees what the kernel wrote: median %.1f us, 99 %% under %.1f us\n", v[v.size()/2]*1e6, v[v.size()*99/100]*1e6);
    CK(hipDeviceSynchronize());
    printf("a wait for an idle card: %.1f us;  a launch alone: %.1f us\n", timed([&] { CK(hipDeviceSynchronize()); }, 0.02)*1e6, timed([&] { flag_it<<<1, 32>>>(flag, 1); }, 0.05)*1e6);
    CK(hipHostFree(flag));
}

// ---- tiles ----
// The processor side of this file is compiled without knowing the generation: only the kernel can tell that it has no matrix instruction.
enum { NO_TILE = INT_MIN };
static __global__ void one_tile(const int8_t *__restrict__ a, const int8_t *__restrict__ b, const uint16_t *__restrict__ x, const uint16_t *__restrict__ y, int *__restrict__ ci, float *__restrict__ cf) {
#if DS4_AMD_TILES
    const int lane = threadIdx.x & 31, col = lane & 15; const int64_t z = blockIdx.x*(int64_t)(blockDim.x/32) + (threadIdx.x >> 5);
    const uint32_t *wa = (const uint32_t *)(a + z*256) + col*4 + ds4_amd::side_first(lane), *wb = (const uint32_t *)(b + z*256) + col*4 + ds4_amd::side_first(lane);
    ds4_amd::side_i8 A, B; for (int i = 0; i < ds4_amd::SIDE_WORDS; ++i) { A[i] = wa[i]; B[i] = wb[i]; }
    ds4_amd::tile_i32 r; for (int l = 0; l < 8; ++l) r.x[l] = l; ds4_amd::mma(r, A, B);
    const uint32_t *ha = (const uint32_t *)(x + z*256) + col*8 + ds4_amd::half_first(lane), *hb = (const uint32_t *)(y + z*256) + col*8 + ds4_amd::half_first(lane);
    ds4_amd::side_f16 X, Y; for (int i = 0; i < ds4_amd::HALF_WORDS; ++i) { ((uint32_t *)&X)[i] = ha[i]; ((uint32_t *)&Y)[i] = hb[i]; }
    ds4_amd::tile_f32 f; for (int l = 0; l < 8; ++l) f.x[l] = 0; ds4_amd::mma(f, X, Y);
    for (int l = 0; l < 8; ++l) { ci[z*256 + ds4_amd::tile_row(l, lane)*16 + col] = r.x[l] - l; cf[z*256 + ds4_amd::tile_row(l, lane)*16 + col] = f.x[l]; }
#else
    ci[blockIdx.x*(int64_t)blockDim.x + threadIdx.x] = NO_TILE;
#endif
}
static void tiles() {
    enum { Z = 64 }; std::vector<int8_t> a(Z*256), b(Z*256); std::vector<uint16_t> x(Z*256), y(Z*256); std::vector<float> xf(Z*256), yf(Z*256);
    for (int i = 0; i < Z*256; ++i) { a[i] = (int8_t)rnd(); b[i] = (int8_t)rnd(); for (int k = 0; k < 2; ++k) { const int v = (int)(rnd() % 33) - 16; _Float16 h = (_Float16)v; memcpy(k ? &y[i] : &x[i], &h, 2); (k ? yf : xf)[i] = (float)v; } }
    gpu<int8_t> A(a.data(), a.size()), B(b.data(), b.size()); gpu<uint16_t> X(x.data(), x.size()), Y(y.data(), y.size()); gpu<int> C(Z*256); gpu<float> F(Z*256); C.clear(); F.clear();
    one_tile<<<Z/8, 256>>>(A.p, B.p, X.p, Y.p, C.p, F.p); std::vector<int> c(Z*256); std::vector<float> f(Z*256); C.get(c.data()); F.get(f.data());
    if (c[0] == NO_TILE) { puts("no matrix instruction in the kernels of this program (RDNA2, or compiled without)"); return; }
    size_t bi = 0, bf = 0, ti = 0;
    for (int z = 0; z < Z; ++z) for (int r = 0; r < 16; ++r) for (int k = 0; k < 16; ++k) {
        int v = 0; float w = 0; for (int i = 0; i < 16; ++i) { v += a[z*256 + r*16 + i]*b[z*256 + k*16 + i]; w += xf[z*256 + r*16 + i]*yf[z*256 + k*16 + i]; }
        bi += c[z*256 + r*16 + k] != v; bf += f[z*256 + r*16 + k] != w; ti += c[z*256 + k*16 + r] != v;
    }
    verdict(!bi, "matrix instruction, int8: results that differ", (double)bi); verdict(!bf, "matrix instruction, halves: results that differ", (double)bf);
    if (bi && !ti) puts("the rows and the columns are the other way round");
    if (bi || bf) for (int r = 0; r < 16; ++r) { for (int k = 0; k < 16; ++k) printf("%8d", c[r*16 + k]); puts(""); }
}

// ---- weights ----
template <int TY> static __global__ void unpack_all(const char *rec, float *out) {       // a wave: a tile of 32 rows; grid.y: the weight whose activation is 1
    __shared__ __align__(16) uint8_t lut[tr<TY>::LUT + 16]; __shared__ int8_t q[256]; __shared__ float2 s[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tile = blockIdx.x*8 + warp, i = blockIdx.y;
    q[threadIdx.x] = threadIdx.x == i; if (threadIdx.x < 8) s[threadIdx.x] = threadIdx.x == i/32 ? make_float2(1, 1) : make_float2(0, 0);
    fill<TY>(lut, threadIdx.x, 256); __syncthreads();
    const cols_t c[1] = {{q, s}}; rec_t<TY> R; fetch<TY>(R, rec + (size_t)tile*32*m5r_bytes_dev(TY), lane);
    float a[1] = {0.0f}; mul<TY, 1>(a, R, c, 0, lut); out[(size_t)(tile*32 + lane)*256 + i] = a[0];
}
template <int TY> static void weights(const char *name) {
    enum { TILES = 256 }; std::vector<uint8_t> rec((size_t)TILES*32*m5r_block_bytes(TY)); const matrix m(TY, TILES*32, 256, rec.data());
    gpu<uint8_t> R(rec.data(), rec.size()); gpu<float> O(m.y.size()); O.clear(); unpack_all<TY><<<dim3(TILES/8, 256), 256>>>((const char *)R.p, O.p);
    std::vector<float> o(m.y.size()); O.get(o.data()); size_t bad = 0, first = ~0ull; for (size_t i = 0; i < o.size(); ++i) if (o[i] != m.y[i] && !(TY == M5R_Q4_K && fabsf(o[i] - m.y[i]) < 1e-4f*fmaxf(fabsf(m.y[i]), 1e-2f))) { if (!bad++) first = i; }
    verdict(!bad, std::string("weights ") + name + ": that differ, of " + std::to_string(o.size()), (double)bad);
    if (bad) printf("  the first: row %zu, weight %zu: %.9g on the card, %.9g by ggml\n", first/256, first%256, o[first], m.y[first]);
}

// ---- experts ----
template <int TY, int NC, int NW> static void pass_on_card(const xjobs &v, int shared, const int8_t *q, const float2 *s, int8_t *h, float2 *hs, float *out) {
    glu_amd<TY, NC, true, NW><<<dim3(QX_FF/32, v.n), NW*32>>>(v, nullptr, shared, q, s, h, hs);
    down_amd<TY, NC, true, NW><<<dim3(QX_WIDTH/(16*NW), v.n), NW*32>>>(v, nullptr, shared, 2*(int64_t)expert::bytes(TY), h, hs, out);
}
template <int TY> static void experts(const char *name) {
    enum { T = 4, PAIRS = T*QX_SLOTS }; static expert sh(M5R_Q8_0); const expert a(TY), b(TY); gpu<uint8_t> SH(sh.w.p, sh.w.n), WA(a.w.p, a.w.n), WB(b.w.p, b.w.n);
    std::vector<float> x((size_t)T*QX_WIDTH); for (auto &f : x) f = ((int)(rnd() % 2001) - 1000)*2e-4f;
    room<int8_t> q(x.size()); room<float2> s(x.size()/32); to8(x.data(), q.p, s.p, x.size()); gpu<int8_t> Q(q.p, q.n); gpu<float2> S(s.p, s.n);
    xjobs v = {}; v.n = 3; const int col[] = {8, 17, 26, 35, 0, 9, 27, 21}; memcpy(v.col, col, sizeof col);
    v.j[0] = {(const char *)SH.p, 4, 0}; v.j[1] = {(const char *)WA.p, 3, 4}; v.j[2] = {(const char *)WB.p, 1, 7};
    gpu<int8_t> H(PAIRS*QX_FF); gpu<float2> HS(PAIRS*QX_FF/32); gpu<float> O(PAIRS*QX_WIDTH); std::vector<int8_t> h[3]; std::vector<float2> hs[3]; std::vector<float> o[3]; double steps = 0, err = 0;
    for (int k = 0; k < 3; ++k) {
        H.clear(); HS.clear(); O.clear();
        if (k == 0) pass_on_card<TY, 4, 2>(v, 1, Q.p, S.p, H.p, HS.p, O.p); else if (k == 1) pass_on_card<TY, 4, 4>(v, 1, Q.p, S.p, H.p, HS.p, O.p); else pass_on_card<TY, 4, 8>(v, 1, Q.p, S.p, H.p, HS.p, O.p);
        h[k].resize(H.n); hs[k].resize(HS.n); o[k].resize(O.n); H.get(h[k].data()); HS.get(hs[k].data()); O.get(o[k].data());
        for (int i = 0; i < 8; ++i) { const int p = col[i], t = p/QX_SLOTS; compare(i < 4 ? sh : i < 7 ? a : b, q.p + t*QX_WIDTH, s.p + t*QX_WIDTH/32, [&](int r) { return h[k][p*QX_FF + r]; }, [&](int r) { return hs[k][(p*QX_FF + r)/32].x; }, o[k].data() + p*QX_WIDTH, steps, err); }
    }
    const bool same = h[0] == h[1] && h[0] == h[2] && !memcmp(o[0].data(), o[1].data(), O.n*4) && !memcmp(o[0].data(), o[2].data(), O.n*4); add(o[0].data(), O.n*4);
    verdict(same, std::string("experts ") + name + ": blocks of 64, 128, 256 agree", same); verdict(steps < 0.52, std::string("experts ") + name + ": gated, steps of int8", steps); verdict(err < 4e-6, std::string("experts ") + name + ": down, relative error", err);
}

// ---- blocks ----
static gpu<uint8_t> *shared_weights = nullptr; static int shared_type = 0;      // one for all the formats and shapes: 1 GiB, not 1 GiB for each
template <int TY, int NW> static void speed(const char *name, double read) {
    // 9 experts a launch, as a pass of one token; 64 a launch, for the kernel alone.  The weights change all the time, over 1 GiB: not from the caches.
    const size_t eb = 2*expert::bytes(TY) + (size_t)QX_WIDTH*(QX_FF/256)*m5r_block_bytes(TY), place = (eb + 255)/256*256; const int n = (int)((1ull << 30)/place);
    gpu<uint8_t> *&W = shared_weights; int &kind = shared_type; if (kind != TY) { delete W; W = new gpu<uint8_t>((size_t)n*place); std::vector<uint8_t> r(place*8); { const size_t bb = m5r_block_bytes(TY); std::vector<uint8_t> raw(r.size()/bb*bb); for (auto &b : raw) b = (uint8_t)(rnd() >> 11); (void)bb; memcpy(r.data(), raw.data(), raw.size()); }
        for (int i = 0; i < n; i += 8) CK(hipMemcpy(W->p + (size_t)i*place, r.data(), std::min(8, n - i)*place, hipMemcpyHostToDevice)); kind = TY; }
    gpu<int8_t> Q(8*QX_WIDTH), H(72*QX_FF); gpu<float2> S(8*QX_WIDTH/32), HS(72*QX_FF/32); gpu<float> O(72*QX_WIDTH); CK(hipMemset(Q.p, 3, Q.n)); S.clear(); H.clear(); HS.clear();
    double gbs[3];
    for (int k = 0; k < 3; ++k) {                          // one token; four tokens on the same experts; many experts
        const int jobs = k == 2 ? 64 : 9, cnt = k == 1 ? 4 : 1; int at = 0; xjobs v = {}; v.n = jobs; int c = 0; for (int j = 0; j < jobs; ++j) { v.j[j].cnt = cnt; v.j[j].first = c; for (int i = 0; i < cnt; ++i) v.col[c++] = cnt == 4 ? i*QX_SLOTS + j : j % 72; }
        const double t = timed([&] { for (int j = 0; j < jobs; ++j) { v.j[j].w = (const char *)W->p + (size_t)at*place; at = (at + 7919) % n; } if (k == 1) pass_on_card<TY, 4, NW>(v, 0, Q.p, S.p, H.p, HS.p, O.p); else pass_on_card<TY, 1, NW>(v, 0, Q.p, S.p, H.p, HS.p, O.p); }, 0.1, 5);
        gbs[k] = jobs*eb/t/1e9;
    }
    printf("BLOCK type %2d %-8s %3d lanes: 9 experts %7.1f GB/s, 9 experts for 4 tokens %7.1f, 64 experts %7.1f", TY, name, NW*32, gbs[0], gbs[1], gbs[2]);
    if (read > 0) printf(", %3.0f %% of memory%s", 100*gbs[2]/read, gbs[2] < 0.35*read ? " DIAGNOSE" : gbs[2] < 0.5*read ? " UNDER 50" : ""); puts(""); fflush(stdout);
}
template <int TY> static void blocks(const char *name, double read) { speed<TY, 2>(name, read); speed<TY, 4>(name, read); speed<TY, 8>(name, read); }

// ---- prompt ----
// tiled_word and tiled_scale of cuda/mistral5/iq_batch.cuh, for the processor
static int64_t word_at(int64_t c, int w, int cols) { return (c >> 3)*2*cols + (w >> 4)*128 + ((c & 7)*4 + (w & 3))*4 + ((w >> 2) & 3); }
static int64_t scale_at(int64_t c, int b, int cols) { return (c >> 3)*(cols/4) + b*8 + (c & 7); }
template <int TY, int DT, int NT> static void prompt(const char *name) {
    enum { N = 45, NE = 2 }; const expert a(TY, DT), b(TY, DT); gpu<uint8_t> WA(a.w.p, a.w.n), WB(b.w.p, b.w.n); const char *const at[NE] = {(const char *)WA.p, (const char *)WB.p}; const int bounds[NE + 1] = {0, 34, N};
    std::vector<float> x((size_t)N*QX_WIDTH); for (auto &f : x) f = ((int)(rnd() % 2001) - 1000)*2e-4f;
    room<int8_t> q(x.size()); room<float2> s(x.size()/32); to8(x.data(), q.p, s.p, x.size()); room<int8_t> tq((size_t)48*QX_WIDTH); room<float2> ts((size_t)48*QX_WIDTH/32);
    for (int c = 0; c < N; ++c) { for (int w = 0; w < QX_WIDTH/4; ++w) memcpy(tq.p + 4*word_at(c, w, QX_WIDTH), q.p + (size_t)c*QX_WIDTH + 4*w, 4); for (int k = 0; k < QX_WIDTH/32; ++k) ts[scale_at(c, k, QX_WIDTH)] = s[(size_t)c*(QX_WIDTH/32) + k]; }
    gpu<const char *> AT(at, NE); gpu<int> BO(bounds, NE + 1); gpu<int8_t> Q(tq.p, tq.n), H((size_t)48*QX_FF); gpu<float2> S(ts.p, ts.n), HS((size_t)48*QX_FF/32); gpu<float> O((size_t)N*QX_WIDTH); H.clear(); HS.clear(); O.clear();
    batch_args u = {}; u.addr = AT.p; u.bounds = BO.p; u.n = N; u.glu = expert::bytes(TY); u.q = Q.p; u.s = S.p; u.cols = QX_WIDTH; u.rows = QX_FF; u.out8 = H.p; u.outs = HS.p;
    batch_args d = {}; d.addr = AT.p; d.off = 2*expert::bytes(TY); d.bounds = BO.p; d.n = N; d.q = H.p; d.s = HS.p; d.cols = QX_FF; d.rows = QX_WIDTH; d.out = O.p; d.across = 1;
    const int groups = (40 + NT*32 - 1)/(NT*32); batch<TY, NT, 2><<<dim3(QX_FF/32, NE, groups), 256>>>(u); batch<DT, NT, 0><<<dim3(groups, NE, QX_WIDTH/32), 256>>>(d);
    std::vector<int8_t> h(H.n); std::vector<float2> hs(HS.n); std::vector<float> o(O.n); H.get(h.data()); HS.get(hs.data()); O.get(o.data()); double steps = 0, err = 0;
    for (int c = 0; c < N; c += c == 33 ? 1 : 11) compare(c < 34 ? a : b, q.p + (size_t)c*QX_WIDTH, s.p + (size_t)c*QX_WIDTH/32, [&](int r) { return h[word_at(c, r >> 2, QX_FF)*4 + (r & 3)]; }, [&](int r) { return hs[scale_at(c, r >> 5, QX_FF)].x; }, o.data() + (size_t)c*QX_WIDTH, steps, err);
    add(o.data(), o.size()*4); const std::string w = std::string("prompt ") + name + " by " + std::to_string(NT*32); verdict(steps < 0.52, w + ": gated, steps of int8", steps); verdict(err < 4e-6, w + ": down, relative error", err);
}
template <int TY, int DT> static void prompt_speed(const char *name) {      // 64 experts of 200 tokens: a chunk of 1600
    enum { NE = 64, C = 200, T = NE*C }; const size_t eb = 2*expert::bytes(TY) + (size_t)QX_WIDTH*(QX_FF/256)*m5r_block_bytes(DT); std::vector<uint8_t> r(NE*eb); for (auto &b : r) b = (uint8_t)(rnd() >> 11); gpu<uint8_t> W(r.data(), r.size());
    std::vector<const char *> at; std::vector<int> bo(1, 0); for (int e = 0; e < NE; ++e) { at.push_back((const char *)W.p + e*eb); bo.push_back(bo.back() + C); }
    gpu<const char *> AT(at.data(), NE); gpu<int> BO(bo.data(), NE + 1); gpu<int8_t> Q((size_t)T*QX_WIDTH), H((size_t)T*QX_FF); gpu<float2> S((size_t)T*QX_WIDTH/32), HS((size_t)T*QX_FF/32); gpu<float> O((size_t)T*QX_WIDTH); CK(hipMemset(Q.p, 3, Q.n)); S.clear();
    batch_args u = {}; u.addr = AT.p; u.bounds = BO.p; u.n = T; u.glu = expert::bytes(TY); u.q = Q.p; u.s = S.p; u.cols = QX_WIDTH; u.rows = QX_FF; u.out8 = H.p; u.outs = HS.p; u.across = 1;
    batch_args d = {}; d.addr = AT.p; d.off = 2*(uint64_t)expert::bytes(TY); d.bounds = BO.p; d.n = T; d.q = H.p; d.s = HS.p; d.cols = QX_FF; d.rows = QX_WIDTH; d.out = O.p; d.across = 1;
    const auto run = [&](auto nt) { constexpr int NT = decltype(nt)::value; const int groups = (C + 7 + NT*32 - 1)/(NT*32); return timed([&] { batch<TY, NT, 2><<<dim3(groups, NE, QX_FF/32), 256>>>(u); batch<DT, NT, 0><<<dim3(groups, NE, QX_WIDTH/32), 256>>>(d); }, 0.1, 5); };
    const double t[3] = {run(std::integral_constant<int, 1>()), run(std::integral_constant<int, 2>()), run(std::integral_constant<int, 4>())};
    printf("PROMPT %-16s (%s), %d tokens for %d experts: by 32 columns %.3f ms, 64: %.3f, 128: %.3f; %.2f thousand billion products a second\n", name, KIND, T, NE, t[0]*1e3, t[1]*1e3, t[2]*1e3, 3.0*QX_WIDTH*QX_FF*T/std::min(t[0], std::min(t[1], t[2]))/1e12); fflush(stdout);
}

// ---- attention ----
template <bool LOW> static void attention(unsigned T, unsigned H, unsigned Hkv, unsigned pos0, bool sparse, bool speed = false) {
    const attention_case c(T, H, Hkv, pos0, sparse); gpu<uint8_t> K(c.k.data(), c.k.size()), V(c.v.data(), c.v.size()); gpu<float> Q(c.q.data(), c.q.size()), G(c.gate.data(), c.gate.size()), O(c.want.size()); gpu<unsigned> L(c.list.data(), c.list.size()), N(c.counts.data(), c.counts.size());
    const auto run = [&] { qwen4_cuda::attention_tiles<LOW><<<dim3(Hkv, c.pairs), 256>>>(O.p, Q.p, G.p, (const __half *)K.p, (const __half *)V.p, sparse ? L.p : nullptr, sparse ? N.p : nullptr, H, Hkv, T, pos0, c.stride, sparse, c.scale); };
    CK(hipMemset(O.p, 0x7F, O.n*4)); run(); std::vector<float> o(O.n); O.get(o.data()); const double far = c.far(o.data()); verdict(far < (LOW ? 5e-6 : 2e-3), c.name(LOW), far);
    if (speed) printf("ATTENTION %u tokens, %u keys, %s: %.3f ms\n", T, pos0 + T, LOW ? "two halves" : "one half", timed(run)*1e3);
}
static void index_scores(unsigned T, unsigned N, unsigned H, unsigned pos0, unsigned ratio) {
    const index_case c(T, N, H, pos0, ratio); gpu<uint16_t> K(c.k.data(), c.k.size()); gpu<float> Q(c.q.data(), c.q.size()), O(c.want.size());
    const auto run = [&] { qwen4_cuda::idx_score_tiles<<<dim3(std::max(1u, std::min(16u, N/512)), (T + 15)/16), 128>>>(O.p, Q.p, (const __half *)K.p, T, N, H, pos0, ratio); };
    CK(hipMemset(O.p, 0x7F, O.n*4)); run(); std::vector<float> o(O.n); O.get(o.data()); const double far = c.far(o.data()); verdict(far < 5e-6, "scores of the indexer, " + std::to_string(T) + " tokens, " + std::to_string(N) + " blocks", far);
    printf("INDEX %u tokens, %u blocks: %.3f ms\n", T, N, timed(run)*1e3);
}
static void attentions() {
    if (ds4_amd::generation() < 11) { puts("no matrix instruction on this card: the scalar kernels are used"); return; }
#if defined(DS4_AMD_NO_TILES)
    puts("compiled without matrix instructions"); return;
#endif
    attention<true>(5, 16, 2, 60, false); attention<true>(4, 16, 2, 61, true); attention<false>(3, 16, 2, 40, true);
    attention<true>(64, 16, 2, 1984, true, true); attention<true>(64, 16, 2, 1984, false, true); attention<false>(64, 16, 2, 1984, false, true); index_scores(19, 150, 4, 500, 4); index_scores(512, 2000, 4, 7488, 4);
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0); const std::string what = argc > 1 ? argv[1] : ""; ggml_init({1 << 20, nullptr, false});
    int n = 0, version = 0; hipDeviceProp_t p; size_t left = 0, all = 0; if (hipGetDeviceCount(&n) != hipSuccess || n < 1) { puts("no card that HIP can see"); return 1; }
    CK(hipGetDeviceProperties(&p, 0)); CK(hipMemGetInfo(&left, &all)); hipRuntimeGetVersion(&version);
    if (what == "card") {
        printf("CARD %s, %s, %d compute units, %zu MiB, %zu MiB left, HIP %d\n", p.name, p.gcnArchName, p.multiProcessorCount, all >> 20, left >> 20, version);
        printf("clock at most %d MHz, memory %d MHz on %d bits, PCI %04x:%02x\n", p.clockRate/1000, p.memoryClockRate/1000, p.memoryBusWidth, p.pciDomainID, p.pciBusID); }
    else if (what == "memory") memory();
    else if (what == "tiles") tiles();
    else if (what == "weights") { weights<M5R_IQ2_XXS>("IQ2_XXS"); weights<M5R_IQ2_S>("IQ2_S"); weights<M5R_IQ3_XXS>("IQ3_XXS"); weights<M5R_IQ2_XS>("IQ2_XS"); weights<M5R_IQ3_S>("IQ3_S"); weights<M5R_IQ1_M>("IQ1_M"); weights<M5R_Q8_0>("Q8_0"); weights<M5R_Q4_K>("Q4_K"); }
    else if (what == "experts") { experts<M5R_IQ3_XXS>("IQ3_XXS"); experts<M5R_IQ2_XXS>("IQ2_XXS"); experts<M5R_IQ2_S>("IQ2_S"); experts<M5R_IQ3_S>("IQ3_S"); printf("sum %016llx\n", (unsigned long long)sum); }
    else if (what == "blocks") { const double read = argc > 2 ? atof(argv[2]) : 0; printf("%s\n", KIND); blocks<M5R_IQ2_XXS>("IQ2_XXS", read); blocks<M5R_IQ2_S>("IQ2_S", read); blocks<M5R_IQ3_XXS>("IQ3_XXS", read); blocks<M5R_IQ3_S>("IQ3_S", read); blocks<M5R_IQ2_XS>("IQ2_XS", read); blocks<M5R_IQ1_M>("IQ1_M", read); }
    else if (what == "prompt") {
        prompt<M5R_IQ3_XXS, M5R_IQ2_S, 1>("IQ3_XXS/IQ2_S"); prompt<M5R_IQ2_XXS, M5R_IQ3_XXS, 2>("IQ2_XXS/IQ3_XXS"); prompt<M5R_IQ2_S, M5R_Q8_0, 4>("IQ2_S/Q8_0"); printf("sum %016llx\n", (unsigned long long)sum);
        prompt_speed<M5R_IQ3_XXS, M5R_IQ3_XXS>("IQ3_XXS"); prompt_speed<M5R_IQ2_S, M5R_IQ2_S>("IQ2_S"); prompt_speed<M5R_IQ2_XXS, M5R_IQ2_XXS>("IQ2_XXS"); prompt_speed<M5R_IQ3_S, M5R_IQ3_S>("IQ3_S"); }
    else if (what == "attention") attentions();
    else if (what == "ballast") { const size_t keep = (size_t)(argc > 2 ? atoi(argv[2]) : 11264) << 20; void *b = nullptr; if (left > keep) { CK(hipMalloc(&b, left - keep)); CK(hipMemset(b, 0, left - keep)); } CK(hipMemGetInfo(&left, &all)); printf("LEFT %zu MiB\n", left >> 20); fflush(stdout); sleep(argc > 3 ? atoi(argv[3]) : 60); _exit(0); }
    else { fprintf(stderr, "usage: %s card|memory|tiles|weights|experts|blocks [GB/s]|prompt|attention\n", argv[0]); return 1; }
    fflush(stdout); if (failed) printf("%d FAILED\n", failed); else puts("all good");
    fflush(stdout); _exit(failed ? 2 : 0);                   // without the end of the runtime, which can hang after a fault
}
