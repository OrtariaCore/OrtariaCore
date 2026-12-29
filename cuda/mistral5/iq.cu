#include "iq.h"
#include "iq.cuh"
#include "iq_batch.cuh"
#include "iq_half.cuh"
#include "iq_layer.cuh"
#include <climits>
#include <cstdio>
#include <cstdlib>
using namespace m5iq;

static int8_t *g_q, *g_eq; static float2 *g_s, *g_es; static size_t g_cap;      // never moved: CUDA graphs keep the addresses
static size_t g_latent;                                               // activations of the tokens of a prompt, before those of its pairs
static int *g_count;                                                   // router blocks that ended
static float *g_wide; static int *g_wide_count;                        // dense_wide: sums of the quarters, how many are there
enum { WIDE_GROUPS = 8, MADE_ROWS = 8, MADE_COLS = 8192 };
static struct { int8_t *q; float2 *s; const float *x; int T, cols; } g_made[IQ_MADE];
static bool g_fuse;
static struct { const int8_t *q; const float2 *s; const float *x; int T, cols; } g_lent;
void m5iq_lend(const float *x, int T, int cols, const int8_t *q, const float2 *s) { g_lent = {q, s, x, T, cols}; }
static int g_wide_from = INT_MAX;
void m5iq_wide(int columns) { g_wide_from = columns > 0 ? (columns < 64 ? 64 : columns) : INT_MAX; }
int m5iq_wide_from(void) { return g_wide_from; }
static int g_across;
void m5iq_across(int on) { g_across = on != 0; }
int m5iq_goes_across(void) { return g_across; }
static bool g_half;
#ifdef __HIP_PLATFORM_AMD__
void m5iq_half(int on) { g_half = on != 0 && ds4_amd::generation() >= 11; }      // RDNA2 has no matrix instruction
#else
void m5iq_half(int on) { g_half = on != 0; }
#endif
int m5iq_ready(void) {
    float *t = 0;                                                       // 32 floats, their int8, their pair
    if (cudaMalloc(&t, 256) != cudaSuccess) return 0;
    cudaMemset(t, 0, 256);
    quantize<<<1, 8>>>(t, (int8_t *)(t + 32), (float2 *)(t + 48), 8);
    const bool ran = cudaDeviceSynchronize() == cudaSuccess;
    cudaFree(t);
    return ran;
}
static int g_deep;
void m5iq_deep(int blocks) { g_deep = blocks < 0 ? 0 : blocks; }
int m5iq_deep_from(void) { return g_deep; }
static struct { const float *x; int T, cols; } g_tiled;
int m5iq_tiled(const float *x, int T, int cols, int8_t **q, float2 **s) {
    if (T <= 16 || ((size_t)T + 7)/8*8*cols > g_cap) return 0;
    g_tiled = {x, T, cols}; *q = g_q; *s = g_s;
    return 1;
}
void m5iq_fuse(int on) { g_fuse = on && g_made[0].q; for (auto &m : g_made) m.x = 0; }
void m5iq_spoil(const float *x) { for (auto &m : g_made) if (m.x == x) m.x = 0; }
void m5iq_place(int place, int8_t **q, float2 **s) { *q = g_made[place].q; *s = g_made[place].s; }
int m5iq_make(int place, const float *x, int T, int cols, int8_t **q, float2 **s) {
    m5iq_spoil(x);
    if (!g_fuse || T > MADE_ROWS || cols > MADE_COLS || cols % 32) return 0;
    auto &m = g_made[place]; m.x = x; m.T = T; m.cols = cols; *q = m.q; *s = m.s;
    return 1;
}
int m5iq_made(const float *x, int T, int cols) {
    for (int i = 0; g_fuse && i < IQ_MADE; ++i) if (g_made[i].x == x && x && T <= g_made[i].T && cols == g_made[i].cols) return i;
    return -1;
}
int *m5iq_counts(void) { return g_wide_count ? g_wide_count + WIDE_GROUPS*IQ_WIDE_TILES : 0; }

static int check(const char *what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return 1;
    fprintf(stderr, "ds4: %s: %s\n", what, cudaGetErrorString(e));
    return 0;
}
int m5iq_reserve(int max_tokens, int max_cols, size_t *bytes) {
    const size_t n = ((size_t)max_tokens + 7)/8*8*max_cols;     // prompts: columns by 8
    if (g_q && n <= g_cap) { if (bytes) *bytes = 0; return 1; }
    if (g_q) return 0;
    if (cudaMalloc(&g_q, n) != cudaSuccess || cudaMalloc(&g_s, n/32*sizeof(float2)) != cudaSuccess ||
        cudaMalloc(&g_count, sizeof(int)) != cudaSuccess || cudaMemset(g_count, 0, sizeof(int)) != cudaSuccess) return check("low-bit buffers");
    const size_t wide = (size_t)WIDE_GROUPS*IQ_WIDE_TILES*4*4*32*sizeof(float), counts = (WIDE_GROUPS*IQ_WIDE_TILES + 8)*sizeof(int), one = (size_t)MADE_ROWS*MADE_COLS;
    if (cudaMalloc(&g_wide, wide) != cudaSuccess || cudaMalloc(&g_wide_count, counts) != cudaSuccess || cudaMemset(g_wide_count, 0, counts) != cudaSuccess) return check("low-bit buffers");
    for (auto &m : g_made) if (cudaMalloc(&m.q, one) != cudaSuccess || cudaMalloc(&m.s, one/32*sizeof(float2)) != cudaSuccess) return check("low-bit buffers");
    g_cap = n; if (bytes) *bytes = n + n/4 + wide + counts + IQ_MADE*(one + one/4);
    return 1;
}
int m5iq_known(int type, int cols, int rows) { return m5r_block_bytes(type) && cols % 256 == 0 && (type == M5R_BF16 || rows % 32 == 0); }

static dense_plan plan_for(dense_args &a) { return plan_dense(a, a.T); }
template <int NC> static void dense_launch(dense_args &a, cudaStream_t st) { const dense_plan p = plan_dense(a, NC); dense<NC><<<dim3(p.blocks, (a.T + NC - 1)/NC), p.threads, p.smem, st>>>(a); }
static void quant(const float *x, int8_t *q, float2 *s, size_t n, cudaStream_t st) { quantize<<<(unsigned)((n/4 + 255)/256), 256, 0, st>>>(x, q, s, (int)(n/4)); }

static void quant_tiled(const float *x, int8_t *q, float2 *s, int T, int cols, cudaStream_t st) {
    const bool there = q == g_q && g_tiled.x == x && x && g_tiled.T == T && g_tiled.cols == cols;
    g_tiled.x = 0;
    if (there) return;
    quantize_tiled<<<dim3((cols/4 + 255)/256, T), 256, 0, st>>>(x, q, s, cols);
}
int m5iq_quant_slot(const float *x, int slot, int n, cudaStream_t st) { if (n % 32 || n > IQ_SLOT) return 0; quant(x, g_q + (size_t)slot*IQ_SLOT, g_s + (size_t)slot*(IQ_SLOT/32), (size_t)n, st); return check("low-bit activations"); }
// `off`: columns before the first one of a matrix, up to the multiple of 8
template <int TY, int UP> static void batch_launch(batch_args a, int n, int max_cols, int off, cudaStream_t st) {
    a.across = g_across;
    if (max_cols <= 32) batch_best<TY, 1, UP>(a, n, max_cols + off, st);
    else if (max_cols <= g_wide_from) batch_best<TY, 2, UP>(a, n, max_cols + off, st);
    else batch_best<TY, 4, UP>(a, n, max_cols + off, st);
}
#define IQ_EXPERT_TYPES(X) X(M5R_Q3_K) X(M5R_IQ1_S) X(M5R_IQ1_M) X(M5R_IQ2_XXS) X(M5R_IQ2_XS) X(M5R_IQ2_S) X(M5R_IQ3_XXS) X(M5R_IQ3_S)

static void dense_go(dense_args &a, cudaStream_t st) {
    switch (a.T) {
        case 1: dense_launch<1>(a, st); break;
        case 2: dense_launch<2>(a, st); break;
        case 3: dense_launch<3>(a, st); break;
        case 4: dense_launch<4>(a, st); break;
    }
}
int m5iq_dense(int n, const m5iq_part *p, const float *x, int T, int cols, cudaStream_t st) {
    if (n < 1 || n > 8 || ((size_t)T + 7)/8*8*cols > g_cap) return 0;
    for (int i = 0; i < n; ++i) if (!m5iq_known(p[i].type, cols, p[i].rows)) return 0;
    dense_args a = {}; a.T = T; a.cols = cols; a.q = g_q; a.s = g_s; a.act = -1;
    bool q = false;
    for (int i = 0; i < n; ++i) {
        const bool halves = T > 16 && p[i].rows % 32 == 0 && p[i].type == M5R_BF16 && g_half;      // BF16 takes the floats, but their scales from the int8
        if (p[i].type != M5R_BF16 || halves) { if (!q) { if (T > 4) quant_tiled(x, g_q, g_s, T, cols, st); else quant(x, g_q, g_s, (size_t)T*cols, st); q = true; } }
        if (T > 4 && (p[i].type != M5R_BF16 || halves)) {
            batch_args b = {}; b.w = (const char *)p[i].w; b.q = g_q; b.s = g_s; b.cols = cols; b.rows = p[i].rows; b.n = T; b.out = p[i].out;
            if (halves) { b.across = g_across; halves_launch(b, x, 1, T, 0, st); continue; }
            switch (p[i].type) {
#define X(t) case t: batch_launch<t, 0>(b, 1, T, 0, st); break;
            IQ_EXPERT_TYPES(X) X(M5R_IQ4_XS) X(M5R_Q4_K) X(M5R_Q5_K) X(M5R_Q6_K) X(M5R_Q8_0)
#undef X
            }
            continue;
        }
        a.p[a.np].w = (const char *)p[i].w; a.p[a.np].out = p[i].out; a.p[a.np].type = p[i].type; a.p[a.np].x = x; a.p[a.np].slot = 0; a.p[a.np++].rows = p[i].rows;
    }
    if (T <= 4) { if (a.np) dense_go(a, st); }
    else for (int i = 0; i < a.np; ++i) {
        dense_args b = a; b.np = 1; b.p[0] = a.p[i];
        const dense_plan z = plan_dense(b, 1);
        const int kept = b.nrec*IQ_BF_ROWS*512;
        static int room = -1;                              // shared memory a block of batch_bf16_kept may have
        if (room < 0) room = cudaFuncSetAttribute(batch_bf16_kept, cudaFuncAttributeMaxDynamicSharedMemorySize, 12*IQ_BF_ROWS*512) == cudaSuccess ? 12*IQ_BF_ROWS*512 : ((void)cudaGetLastError(), 0);   // refused: not an error of the launches below
        if (b.nrec <= 12 && kept <= room) { batch_bf16_kept<<<dim3((b.p[0].rows + IQ_BF_ROWS - 1)/IQ_BF_ROWS, (T + IQ_BF_COLS - 1)/IQ_BF_COLS), 32*b.nrec, kept, st>>>(b); continue; }
        batch_bf16<<<dim3((b.p[0].rows + 31)/32, (T + 7)/8), z.threads, 0, st>>>(b);
    }
    return check("low-bit dense product");
}

// A matrix of few rows and many columns cut in `parts` along them: sums[part][T][rows], to be added by whoever reads them.  256 rows
// make 8 blocks for 64 tokens, and half the card waits; in 4 parts they are 32, a quarter as long.
int m5iq_parts(int parts, const m5iq_part &p, const float *x, int T, int cols, cudaStream_t st) {
    if (T <= 16 || p.type != M5R_Q8_0 || cols % (parts*256) || ((size_t)T + 7)/8*8*cols > g_cap || !m5iq_known(p.type, cols, p.rows)) return 0;
    quant_tiled(x, g_q, g_s, T, cols, st);
    batch_args b = {}; b.w = (const char *)p.w; b.stride = (uint64_t)(cols/parts/256)*32*m5r_block_bytes(p.type); b.q = g_q; b.s = g_s; b.pitch = cols; b.cols = cols/parts; b.rows = p.rows; b.n = T; b.out = p.out; b.across = g_across;
    batch_best<M5R_Q8_0, 2, 0>(b, parts, T, st);
    return check("low-bit product in parts");
}

enum { TALL = 6144 };
static int tall_bytes(int NC) { return NC*(TALL + TALL/4 + 384*4); }
int m5iq_dense_rows(int n, const m5iq_part *p, const float *x, int T, int cols, cudaStream_t st) {
    if (n < 1 || n > 8 || T < 1 || T > 16 || (size_t)T*cols > g_cap) return 0;
    dense_args a = {}; a.T = T; a.cols = cols; a.q = g_q; a.s = g_s; a.act = -1; a.np = n;
    bool q = false;
    for (int i = 0; i < n; ++i) {
        if (!m5iq_known(p[i].type, cols, p[i].rows)) return 0;
        q |= p[i].type != M5R_BF16;
        a.p[i].w = (const char *)p[i].w; a.p[i].out = p[i].out; a.p[i].type = p[i].type; a.p[i].rows = p[i].rows; a.p[i].x = x; a.p[i].slot = 0;
    }
    const int made = q ? m5iq_made(x, T, cols) : -1;
    if (q && g_lent.x == x && x && T <= g_lent.T && cols == g_lent.cols) { a.q = const_cast<int8_t *>(g_lent.q); a.s = const_cast<float2 *>(g_lent.s); }
    else if (made >= 0) { a.q = g_made[made].q; a.s = g_made[made].s; }
    else if (q) quant(x, g_q, g_s, (size_t)T*cols, st);
    if (n == 1 && cols == 8192 && p[0].type == M5R_Q8_0 && p[0].rows <= 32*IQ_WIDE_TILES) {       // the way into a hyper-connection
        const dim3 grid(p[0].rows/32*4, T <= 2 ? 1 : (T + 3)/4);
        if (T == 1) dense_wide<1><<<grid, 256, 0, st>>>(a, g_wide, g_wide_count);
        else if (T == 2) dense_wide<2><<<grid, 256, 0, st>>>(a, g_wide, g_wide_count);
        else dense_wide<4><<<grid, 256, 0, st>>>(a, g_wide, g_wide_count);
        return check("low-bit dense rows");
    }
    if (T <= 4) { dense_go(a, st); return check("low-bit dense rows"); }
    dense_args few = a, many = a; few.np = many.np = 0;                                // the few rows in BF16 keep their kernel
    int tiles = 0;
    static const bool raised = [] {                        // shared memory for 6144 columns, more than a kernel gets unless it asks
        const auto ask = [](auto *kernel, int NC) { return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, tall_bytes(NC)) == cudaSuccess; };
        const char *v = getenv("DS4_IQ_TALL");
        const bool good = !(v && *v && !atoi(v)) && ask(dense_tall<6>, 6) && ask(dense_tall<8>, 8);
        (void)cudaGetLastError(); return good;
    }();
    const bool tall = cols == TALL && raised, narrow = (cols <= 4096 && cols % 2048 == 0) || tall;
    for (int i = 0; i < n; ++i) {
        if (narrow && many_takes(p[i].type)) { many.p[many.np++] = a.p[i]; tiles += p[i].rows/32; }
        else few.p[few.np++] = a.p[i];
    }
    if (many.np) {
        const int most = tall ? IQ_BLOCKS/2 : IQ_BLOCKS;
        many.nrec = cols/256; many.warps = tall ? 12 : 8; many.tiles = 1; many.steps = (tiles + most - 1)/most;
        const int NC = T <= 6 ? 6 : 8, smem = tall ? tall_bytes(NC) : NC*(cols + cols/4 + 256*4);
        const dim3 grid((tiles + many.steps - 1)/many.steps, (T + NC - 1)/NC);
        if (tall && NC == 6) dense_tall<6><<<grid, 384, smem, st>>>(many);
        else if (tall) dense_tall<8><<<grid, 384, smem, st>>>(many);
        else if (NC == 6) dense_many<6><<<grid, 256, smem, st>>>(many); else dense_many<8><<<grid, 256, smem, st>>>(many);
    }
    if (few.np) dense_launch<4>(few, st);
    return check("low-bit dense rows");
}

template <int NC> static int up_launch(int ty, const jobs *J, int mj, const char *w, int8_t *h, float2 *hs, int K, float clamp, cudaStream_t st, const int *rd) {
    switch (ty) {
#define X(t) case t: expert_up<t, NC><<<dim3(IQ_FE/256, mj), 256, 0, st>>>(J, mj, w, g_eq, g_es, h, hs, K, clamp, rd); return 1;
    IQ_EXPERT_TYPES(X)
#undef X
    }
    return 0;
}
template <int NC> static int down_launch(int ty, const jobs *J, int mj, const char *w, const int8_t *h, const float2 *hs, float *out, cudaStream_t st, const int *rd) {
    switch (ty) {
#define X(t) case t: expert_down<t, NC><<<dim3(IQ_LD/32, mj), 256, 0, st>>>(J, mj, w, h, hs, out, rd); return 1;
    IQ_EXPERT_TYPES(X)
#undef X
    }
    return 0;
}
int m5iq_experts(const void *J, int mj, const void *up, const void *dn, int ut, int dt, const float *latent, void *h, float *out, int T, int K, float clamp, cudaStream_t st, int slot, const int *ready) {
    if (T < 1 || T > 4 || (size_t)T*IQ_LD > g_cap) return 0;
    int8_t *const hq = (int8_t *)h; float2 *const hs = (float2 *)(hq + (size_t)T*K*IQ_FE);
    const jobs *const j = (const jobs *)J;
    if (slot < 0) quant(latent, g_q, g_s, (size_t)T*IQ_LD, st);
    g_eq = g_q + (slot > 0 ? slot : 0)*IQ_SLOT; g_es = g_s + (slot > 0 ? slot : 0)*(IQ_SLOT/32);
    const char *const u = (const char *)up, *const d = (const char *)dn;
    const int ok = T == 1 ? up_launch<1>(ut, j, mj, u, hq, hs, K, clamp, st, ready) && down_launch<1>(dt, j, mj, d, hq, hs, out, st, ready)
                 : T == 2 ? up_launch<2>(ut, j, mj, u, hq, hs, K, clamp, st, ready) && down_launch<2>(dt, j, mj, d, hq, hs, out, st, ready)
                 :          up_launch<4>(ut, j, mj, u, hq, hs, K, clamp, st, ready) && down_launch<4>(dt, j, mj, d, hq, hs, out, st, ready);
    return ok && check("low-bit experts");
}

#ifdef __HIP_PLATFORM_AMD__
template <int NC> static int experts_late(const jobs *j, int mj, const char *u, const char *d, int ut, int dt, int8_t *hq, float2 *hs, float *out, int K, float clamp, cudaStream_t st, cudaEvent_t up, cudaEvent_t dn) {
    const int *const there = (const int *)1, *const late = (const int *)2;      // see other_turn() in iq.cuh
    return up_launch<NC>(ut, j, mj, u, hq, hs, K, clamp, st, there) && down_launch<NC>(dt, j, mj, d, hq, hs, out, st, there) &&
           cudaStreamWaitEvent(st, up, 0) == cudaSuccess && up_launch<NC>(ut, j, mj, u, hq, hs, K, clamp, st, late) &&
           cudaStreamWaitEvent(st, dn, 0) == cudaSuccess && down_launch<NC>(dt, j, mj, d, hq, hs, out, st, late);
}
int m5iq_experts_late(const void *J, int mj, const void *up, const void *dn, int ut, int dt, void *h, float *out, int T, int K, float clamp, cudaStream_t st, int slot, cudaEvent_t up_there, cudaEvent_t dn_there) {
    if (T < 1 || T > 4 || (size_t)T*IQ_LD > g_cap || slot < 0) return 0;
    int8_t *const hq = (int8_t *)h; float2 *const hs = (float2 *)(hq + (size_t)T*K*IQ_FE);
    const jobs *const j = (const jobs *)J;
    g_eq = g_q + slot*IQ_SLOT; g_es = g_s + slot*(IQ_SLOT/32);
    const char *const u = (const char *)up, *const d = (const char *)dn;
    const int ok = T == 1 ? experts_late<1>(j, mj, u, d, ut, dt, hq, hs, out, K, clamp, st, up_there, dn_there)
                 : T == 2 ? experts_late<2>(j, mj, u, d, ut, dt, hq, hs, out, K, clamp, st, up_there, dn_there)
                 :          experts_late<4>(j, mj, u, d, ut, dt, hq, hs, out, K, clamp, st, up_there, dn_there);
    return ok && check("late low-bit experts");
}
#endif

int m5iq_batch_begin(const float *latent, int T, cudaStream_t st) {
    if ((size_t)T*IQ_LD > g_cap) return 0;
    quant(latent, g_q, g_s, (size_t)T*IQ_LD, st);
    g_latent = (size_t)T*IQ_LD;
    return check("low-bit prompt activations");
}
int m5iq_batch(const void *up, const void *dn, int ut, int dt, const int *src, const int *dst, const int *bounds, const int *xmap,
               int rows, int experts, int max_cols, void *h, float *out, float clamp, cudaStream_t st) {
    // the activations of the pairs, by column, after those of the tokens; `h` holds the rows up to a multiple of 8
    const size_t most = ((size_t)rows + 7)/8*8; int8_t *const pq = g_q + g_latent; float2 *const ps = g_s + g_latent/32;
    if (g_latent + most*IQ_LD > g_cap) return 0;
    gather_tiled<<<dim3(1, rows), 192, 0, st>>>(g_q, g_s, src, pq, ps, IQ_LD);
    int8_t *const hq = (int8_t *)h; float2 *const hs = (float2 *)(hq + most*IQ_FE);
    batch_args a = {}; a.w = (const char *)up; a.stride = (uint64_t)IQ_FE*(IQ_LD/256)*m5r_block_bytes(ut); a.xmap = xmap; a.bounds = bounds; a.n = rows;
    a.q = pq; a.s = ps; a.cols = IQ_LD; a.rows = IQ_FE; a.out8 = hq; a.outs = hs; a.clamp = clamp;
    batch_args b = {}; b.w = (const char *)dn; b.stride = (uint64_t)IQ_LD*(IQ_FE/256)*m5r_block_bytes(dt); b.xmap = xmap; b.bounds = bounds; b.n = rows; b.dst = dst;
    b.q = hq; b.s = hs; b.cols = IQ_FE; b.rows = IQ_LD; b.out = out;
    switch (ut) {
#define X(t) case t: batch_launch<t, 1>(a, experts, max_cols, 7, st); break;
    IQ_EXPERT_TYPES(X)
#undef X
    default: return 0;
    }
    switch (dt) {
#define X(t) case t: batch_launch<t, 0>(b, experts, max_cols, 7, st); break;
    IQ_EXPERT_TYPES(X)
#undef X
    default: return 0;
    }
    return check("low-bit prompt experts");
}

static bool slots_ready() { return g_count && g_cap >= 5*(size_t)IQ_SLOT; }
int m5iq_dense_in(int n, const m5iq_part *p, int T, int cols, int route, int act, float clamp, cudaStream_t st) {
    if (n < 1 || n > 8 || T < 1 || T > 4 || !slots_ready() || (size_t)T*cols > IQ_SLOT || (act >= 0 && (n != 1 || p->type == M5R_BF16 || (size_t)T*p->rows > IQ_SLOT))) return 0;
    if (route && (n != 2 || p[1].type == M5R_BF16 || p[1].type == IQ_F32 || p[1].rows != IQ_LD)) return 0;
    dense_args a = {}; a.T = T; a.cols = cols; a.q = g_q; a.s = g_s; a.act = act; a.clamp = clamp; a.np = n;
    for (int i = 0; i < n; ++i) {
        if (route && !i ? p[i].type != IQ_F32 || p[i].rows != 512 || cols != IQ_E : !m5iq_known(p[i].type, cols, p[i].rows)) return 0;
        a.p[i].w = (const char *)p[i].w; a.p[i].out = p[i].out; a.p[i].type = p[i].type; a.p[i].rows = p[i].rows; a.p[i].x = p[i].x; a.p[i].slot = p[i].slot;
    }
    if (route) a.count = g_count;
    dense_go(a, st);
    return check("low-bit dense products");
}
int m5iq_turn(float *R, const float *u, const float *u_add, const float *write_logit, const float *retain_logit, float max_forget, int n, const m5iq_read *r,
              const float *latent, int latent_slot, int T, float eps, cudaStream_t st) {
    if (T < 1 || T > 4 || n < 0 || n > 2 || !slots_ready()) return 0;
    turn_args a = {}; a.R = R; a.u = u; a.u_add = u_add; a.write_logit = write_logit; a.retain_logit = retain_logit; a.max_forget = max_forget; a.eps = eps; a.n = n; a.T = T;
    for (int i = 0; i < n; ++i) a.r[i] = {r[i].logit, r[i].norm, r[i].out, g_q + (size_t)r[i].slot*IQ_SLOT, g_s + (size_t)r[i].slot*(IQ_SLOT/32), r[i].ln_g, r[i].ln_b, r[i].ln_out};
    if (latent) { a.latent = latent; a.lq = g_q + (size_t)latent_slot*IQ_SLOT; a.ls = g_s + (size_t)latent_slot*(IQ_SLOT/32); }
    turn<<<T + (latent ? 1 : 0), 768, 0, st>>>(a);
    return check("wide residual turn");
}
int m5iq_join(int nj, const m5iq_sum *j, int T, float eps, cudaStream_t st) {
    if (nj < 1 || nj > 2 || T < 1 || T > 4 || !slots_ready()) return 0;
    join_args a = {}; a.T = T; a.eps = eps;
    for (int i = 0; i < nj; ++i) {
        join_one &o = a.j[i];
        if (j[i].n < 0 || j[i].n > 2 || !j[i].x[0]) return 0;
        for (int k = 0; k < 3; ++k) o.x[k] = j[i].x[k];
        o.sum = j[i].sum; o.n = j[i].n; o.stride = nj*IQ_E;         // two joins: their results follow each other
        for (int k = 0; k < o.n; ++k) {
            const m5iq_read &r = j[i].r[k]; const size_t at = (size_t)r.slot*IQ_SLOT + (size_t)i*IQ_E, l = (size_t)r.ln_slot*IQ_SLOT;
            o.r[k] = {r.norm, r.out, g_q + at, g_s + at/32, r.ln_g, r.ln_b, r.ln_slot > 0 ? g_q + l : 0, g_s + l/32};
        }
    }
    join<<<dim3(T, nj), 768, 0, st>>>(a);
    return check("draft norms");
}
int m5iq_gdp_out(const float *o, const float *gate, const float *w, int slot, int T, int dim, float eps, cudaStream_t st) {
    if (T < 1 || T > 4 || dim % 256 || (size_t)T*dim > IQ_SLOT || !slots_ready()) return 0;
    gdp_out<<<dim3(dim/256, T), 256, 0, st>>>(o, gate, w, g_q + (size_t)slot*IQ_SLOT, g_s + (size_t)slot*(IQ_SLOT/32), dim, eps);
    return check("GDP output norm");
}
int m5iq_gather(const float *x, const int *idx, const float *w, const float *norm, int slot, int T, int K, float eps, const void *J, cudaStream_t st, const int *cpu, const int *done, const float *hx) {
    if (T < 1 || T > 4 || (J && T > 1) || !slots_ready()) return 0;
    gather<<<T, 192, 0, st>>>(x, idx, w, norm, g_q + (size_t)slot*IQ_SLOT, g_s + (size_t)slot*(IQ_SLOT/32), K, eps, (const jobs *)J, cpu, done, hx);
    return check("routed experts sum");
}
int m5iq_order(const m5iq_route *r, int latent_type, int T, bool pick, const int *host, void *J, int words, const int *ready, cudaStream_t st) {
    if (words < 1 || words > 1536 || T < 1 || T > 4 || r->K > 15 || !slots_ready()) return 0;
    dense_args a = {}; a.T = T; a.cols = IQ_E; a.np = 2;              // as many blocks as the router had
    a.p[0].type = IQ_F32; a.p[0].rows = 512; a.p[1].type = latent_type; a.p[1].rows = IQ_LD;
    route z = {r->bias, r->logits, r->w, r->idx, g_count, r->host, r->K, r->bias_logit, r->scale, r->latent, g_q + (size_t)r->slot*IQ_SLOT, g_s + (size_t)r->slot*(IQ_SLOT/32), IQ_LD, r->host_q, (float2 *)r->host_s};
    order<<<1, 384, 0, st>>>(z, T, pick ? plan_for(a).blocks : 0, host, (int *)J, (words + 3)/4, ready, r->places);
    return check("choice of experts");
}
