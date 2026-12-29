// The two products of the experts of Qwen4 (`glu` and `down` of cuda/qwen4/qx.cuh) on Radeon, by blocks of 2, 4 or 8 waves.
//
// How many waves suit a card and a format is not known before a card has run them: each count is a kernel, block_waves() picks one.
// The records of a row are always added up one by one, in the same order: the results do not depend on the count, nor on the
// number of tokens served together, and they are those of qx.cuh.  Included by qx.cu, inside its namespace.
#pragma once

// NW waves share the 8 records of a row, for the gates and for the up matrix.
template <int TY, int NC, int NW>
static __device__ __forceinline__ void glu_rows_amd(const xjob &j, const int *col, int at, int tile, const int8_t *q, const float2 *s, uint8_t *near, float *f, int8_t *__restrict__ h, float2 *__restrict__ hs) {
    constexpr int RB = 32*m5r_bytes_dev(TY);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const char *const g = j.w + (int64_t)tile*8*RB;
    int p[NC], row[NC]; cols_t c[NC];
    pairs<NC>(col, j.cnt, at, p);
#pragma unroll
    for (int k = 0; k < NC; ++k) row[k] = p[k]/QX_SLOTS;
    bring<NC>(near, q, s, row, QX_WIDTH, c);
    __syncthreads();
#pragma unroll 1
    for (int r = warp; r < 8; r += NW)
#pragma unroll 1
        for (int m = 0; m < 2; ++m) {                       // the gates, then the up matrix
            float a[NC];
#pragma unroll
            for (int k = 0; k < NC; ++k) a[k] = 0.0f;
            rec_t<TY> R;
            fetch<TY>(R, g + r*RB + m*glu_bytes(TY), lane);
            mul<TY, NC>(a, R, c, r, near + NC*(QX_WIDTH + QX_WIDTH/4));
#pragma unroll
            for (int k = 0; k < NC; ++k) f[(k*16 + m*8 + r)*32 + lane] = a[k];
        }
    __syncthreads();
#pragma unroll 1
    for (int k = warp; k < NC; k += NW) if (at + k < j.cnt) {
        float v = f[(k*16)*32 + lane], w = f[(k*16 + 8)*32 + lane];
#pragma unroll
        for (int i = 1; i < 8; ++i) { v += f[(k*16 + i)*32 + lane]; w += f[(k*16 + 8 + i)*32 + lane]; }
        gated8(v, w, (int64_t)col[at + k]*QX_FF + tile*32, h, hs);
    }
}
#ifdef IQ_LDS_TABLES
#define QX_TABLE(TY) (tr<TY>::LUT)
#else
#define QX_TABLE(TY) 0
#endif
template <int TY, int NC, int NW>
static __device__ __forceinline__ void glu_job_amd(const xjob &j, const int *col, int tile, const int8_t *q, const float2 *s, uint8_t *smem, float *f, int8_t *__restrict__ h, float2 *__restrict__ hs) {
    for (int at = 0; at < j.cnt;) {
        const int left = j.cnt - at;
        if (at) __syncthreads();
        // `near` moves with the number of tokens, and the table comes after it
        if (left == 1 || NC == 1) { fill<TY>(smem + QX_WIDTH*5/4, threadIdx.x, NW*32); glu_rows_amd<TY, 1, NW>(j, col, at, tile, q, s, smem, f, h, hs); at += 1; }
        else if (left == 2) { if constexpr (NC >= 2) { fill<TY>(smem + 2*(QX_WIDTH*5/4), threadIdx.x, NW*32); glu_rows_amd<TY, 2, NW>(j, col, at, tile, q, s, smem, f, h, hs); } at += 2; }
        else { if constexpr (NC == 4) { fill<TY>(smem + 4*(QX_WIDTH*5/4), threadIdx.x, NW*32); glu_rows_amd<TY, 4, NW>(j, col, at, tile, q, s, smem, f, h, hs); } at += 4; }
    }
}
template <int TY, int NC, bool VAL, int NW>
static __global__ void __launch_bounds__(NW*32) glu_amd(const xjobs val, const xjobs *__restrict__ dev, int shared, const int8_t *__restrict__ q, const float2 *__restrict__ s, int8_t *__restrict__ h, float2 *__restrict__ hs) {
    __shared__ __align__(16) uint8_t smem[NC*(QX_WIDTH + QX_WIDTH/4) + QX_TABLE(TY)];
    __shared__ float f[NC*16*32];
    __shared__ int col[QX_ROWS + 1];
    const int y = blockIdx.y;
    if (y >= (VAL ? val.n : dev->n)) return;
    const xjob j = VAL ? val.j[y] : dev->j[y];
    if (threadIdx.x < j.cnt) col[threadIdx.x] = VAL ? val.col[j.first + threadIdx.x] : dev->col[j.first + threadIdx.x];
    __syncthreads();
    if (shared && y == 0) glu_job_amd<M5R_Q8_0, NC, NW>(j, col, blockIdx.x, q, s, smem, f, h, hs);
    else glu_job_amd<TY, NC, NW>(j, col, blockIdx.x, q, s, smem, f, h, hs);
}

// The way back: a tile of 32 rows for two waves, one each of its two records.
template <int TY, int NC, int NW>
static __device__ __forceinline__ void down_job_amd(const xjob &j, int64_t skip, const int *col, const int8_t *__restrict__ h, const float2 *__restrict__ hs, uint8_t *smem, float *f, float *__restrict__ out) {
    constexpr int RB = 32*m5r_bytes_dev(TY);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tile = blockIdx.x*(NW/2) + (warp >> 1);
    const char *const w = j.w + skip + (int64_t)tile*2*RB + (warp & 1)*RB;
    fill<TY>(smem + NC*(QX_FF + QX_FF/4), threadIdx.x, NW*32);
    const auto run = [&](auto width, int at) {
        constexpr int N = decltype(width)::value;
        int p[N]; cols_t c[N]; float acc[N];
        pairs<N>(col, j.cnt, at, p);
        bring<N>(smem, h, hs, p, QX_FF, c);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < N; ++k) acc[k] = 0.0f;
        rec_t<TY> R;
        fetch<TY>(R, w, lane);
        mul<TY, N>(acc, R, c, warp & 1, smem + NC*(QX_FF + QX_FF/4));
#pragma unroll
        for (int k = 0; k < N; ++k) f[(k*NW + warp)*32 + lane] = acc[k];
        __syncthreads();
        if (!(warp & 1))
#pragma unroll
            for (int k = 0; k < N; ++k) if (at + k < j.cnt) out[(int64_t)p[k]*QX_WIDTH + tile*32 + lane] = acc[k] + f[(k*NW + warp + 1)*32 + lane];
    };
    for (int at = 0; at < j.cnt;) {
        const int left = j.cnt - at;
        if (at) __syncthreads();
        if (left == 1 || NC == 1) { run(std::integral_constant<int, 1>(), at); at += 1; }
        else if (left == 2) { if constexpr (NC >= 2) run(std::integral_constant<int, 2>(), at); at += 2; }
        else { if constexpr (NC == 4) run(std::integral_constant<int, 4>(), at); at += 4; }
    }
}
template <int TY, int NC, bool VAL, int NW>
static __global__ void __launch_bounds__(NW*32) down_amd(const xjobs val, const xjobs *__restrict__ dev, int shared, int64_t skip, const int8_t *__restrict__ h, const float2 *__restrict__ hs, float *__restrict__ out) {
    __shared__ __align__(16) uint8_t smem[NC*(QX_FF + QX_FF/4) + QX_TABLE(TY)];
    __shared__ float f[NC*NW*32];
    __shared__ int col[QX_ROWS + 1];
    const int y = blockIdx.y;
    if (y >= (VAL ? val.n : dev->n)) return;
    const xjob j = VAL ? val.j[y] : dev->j[y];
    if (threadIdx.x < j.cnt) col[threadIdx.x] = VAL ? val.col[j.first + threadIdx.x] : dev->col[j.first + threadIdx.x];
    __syncthreads();
    if (shared && y == 0) down_job_amd<M5R_Q8_0, NC, NW>(j, 2*(int64_t)glu_bytes(M5R_Q8_0), col, h, hs, smem, f, out);
    else down_job_amd<TY, NC, NW>(j, skip, col, h, hs, smem, f, out);
}

// Waves of a block for the experts of a type: DS4_AMD_BLOCK_<type of GGUF> or DS4_AMD_BLOCK, in lanes (64, 128 or 256), else what
// is expected of the generation, to be settled by essai7900: 128 with sdot4, 256 with sudot4.
static int block_waves(int type) {
    static int kept[64];                                    // 0: not asked yet
    if (type < 0 || type >= 64) return 8;
    if (kept[type]) return kept[type];
    char name[32]; snprintf(name, sizeof name, "DS4_AMD_BLOCK_%d", type);
    const char *v = getenv(name); if (!v || !*v) v = getenv("DS4_AMD_BLOCK");
    int n = v && *v ? atoi(v)/32 : ds4_amd::generation() >= 11 ? 8 : 4;
    if (n != 2 && n != 4 && n != 8) n = 8;
    return kept[type] = n;
}
template <int TY, int NC, bool VAL> static void glu_launch(const xjobs &v, const xjobs *J, int jobs, int shared, const int8_t *q, const float2 *s, int8_t *h, float2 *hs, cudaStream_t st) {
    const int n = block_waves(TY); const dim3 grid(QX_FF/32, jobs);
    if (n == 2) glu_amd<TY, NC, VAL, 2><<<grid, 64, 0, st>>>(v, J, shared, q, s, h, hs);
    else if (n == 4) glu_amd<TY, NC, VAL, 4><<<grid, 128, 0, st>>>(v, J, shared, q, s, h, hs);
    else glu_amd<TY, NC, VAL, 8><<<grid, 256, 0, st>>>(v, J, shared, q, s, h, hs);
}
template <int TY, int NC, bool VAL> static void down_launch(const xjobs &v, const xjobs *J, int jobs, int shared, int64_t skip, const int8_t *h, const float2 *hs, float *out, cudaStream_t st) {
    const int n = block_waves(TY); const dim3 grid(QX_WIDTH/(16*n), jobs);
    if (n == 2) down_amd<TY, NC, VAL, 2><<<grid, 64, 0, st>>>(v, J, shared, skip, h, hs, out);
    else if (n == 4) down_amd<TY, NC, VAL, 4><<<grid, 128, 0, st>>>(v, J, shared, skip, h, hs, out);
    else down_amd<TY, NC, VAL, 8><<<grid, 256, 0, st>>>(v, J, shared, skip, h, hs, out);
}
