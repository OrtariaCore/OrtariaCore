// `batch` of cuda/mistral5/iq_batch.cuh on Radeon: the same arguments, blocks, sums in the same order, so the same results.
// Included by that file, inside its namespace.
//
// RDNA3 and RDNA4: tiles of 16 rows by 16 columns, a lane has 8 rows of one column (ds4_amd_tiles.cuh).
// RDNA2 has no matrix instruction: a lane has one column and 4*NT rows, and takes the weights, which a wave shares, with sdot4.
template <int TY, int NT, int UP>
static __global__ void __launch_bounds__(256) batch(const batch_args a) {
    using t = tr<TY>;
    constexpr int NC = NT*32, RB = 32*m5r_bytes_dev(TY);
    const int e = blockIdx.y, tile = a.across ? blockIdx.z : blockIdx.x, b0 = a.bounds ? a.bounds[e] : 0, b1 = a.bounds ? a.bounds[e + 1] : a.n;
    const int at = (b0 & ~7) + (a.across ? blockIdx.x : blockIdx.z)*NC;      // its columns: b0 .. b1 - 1 of `at`, at + 1 ..
    if (at >= b1 || b0 >= b1) return;
#ifdef IQ_LDS_TABLES
    __shared__ __align__(16) uint8_t lut[t::LUT + 16];
#else
    uint8_t *const lut = nullptr;
#endif
    __shared__ __align__(16) uint8_t W[32*IQ_ROW > NC*32*4*(UP > 0) ? 32*IQ_ROW : NC*32*4*(UP > 0)];
    __shared__ __align__(16) float S[17][32];              // scales [half][place of the row]; for Q4_K and Q5_K the offsets are in [8 + block]
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int id = a.xmap ? a.xmap[e] : e;
    const int64_t pitch = UP == 0 && a.pitch ? a.pitch : a.cols, part = UP == 0 && a.pitch ? e : 0;
    const char *w = (a.addr ? a.addr[id] + a.off : a.w + (uint64_t)id*a.stride) + (uint64_t)tile*(pitch/256)*RB;
    fill<TY>(lut, threadIdx.x, 256);
#ifdef IQ_LDS_TABLES
    __syncthreads();
#endif
#if DS4_AMD_TILES
    // 2 x 4 waves: 16 rows by CT tiles of 16 columns.  32 columns leave half of the waves with the decoding only.
    enum { CT = NT == 4 ? 2 : 1, CELLS = 8 };
    const int r0 = (warp & 1)*16, nt = warp >> 1, side = lane >> 4;
    const auto column = [&](int i) { return (nt + 4*i)*16 + (lane & 15); };          // of the block
    const auto row = [&](int l) { return r0 + ds4_amd::tile_row(l, lane); };
#else
    enum { CT = 1, CELLS = 4*NT };
    const int r0 = warp/NT*CELLS, nt = warp % NT;
    const auto column = [&](int) { return nt*32 + lane; };
    const auto row = [&](int l) { return r0 + l; };
#endif
    const bool none = column(0) - (column(0) & 15) >= NC || at + column(0) - (column(0) & 15) >= b1;      // no column for these lanes
    const uint4 *q[CT]; const float2 *s[CT];
#pragma unroll
    for (int i = 0; i < CT; ++i) {
        const int c = at + column(i); const int64_t g = min(c >> 3, (a.n - 1) >> 3)*8;
        q[i] = (const uint4 *)(a.q + g*pitch + part*(a.cols/64)*512 + (c & 7)*64); s[i] = a.s + g*(pitch/32) + part*(a.cols/32)*8 + (c & 7);
    }
    float acc[CT][CELLS], gate[UP == 2 ? CT : 1][CELLS];
#pragma unroll
    for (int i = 0; i < CT; ++i)
#pragma unroll
        for (int l = 0; l < CELLS; ++l) acc[i][l] = 0.0f;
    for (int pass = 0; pass < (UP == 2 ? 2 : 1); ++pass) {
    if (UP == 2 && pass) {
        w += a.glu - (uint64_t)(a.cols/256)*RB;
#pragma unroll
        for (int i = 0; i < CT; ++i)
#pragma unroll
            for (int l = 0; l < CELLS; ++l) { gate[UP == 2 ? i : 0][l] = acc[i][l]; acc[i][l] = 0.0f; }
    }
    for (int r = 0; r < a.cols/256; ++r, w += RB) {
        {
            uint4 v[2]; float f0, f1, mn;
            switch (warp) {
#define IQ_B(b) case b: dec<TY, b>(w, lane, lut, v, f0, f1, mn); break;
            IQ_B(0) IQ_B(1) IQ_B(2) IQ_B(3) IQ_B(4) IQ_B(5) IQ_B(6) default: dec<TY, 7>(w, lane, lut, v, f0, f1, mn);
#undef IQ_B
            }
            ((uint4 *)(W + lane*IQ_ROW))[2*warp] = v[0]; ((uint4 *)(W + lane*IQ_ROW))[2*warp + 1] = v[1];
            const int p = ds4_amd::tile_place(lane);
            if constexpr (t::HALF) { S[2*warp][p] = f0; S[2*warp + 1][p] = f1; }
            else { S[warp][p] = f0; if (with_min(TY)) S[8 + warp][p] = mn; }
        }
        __syncthreads();
        if (!none)
#pragma unroll 1
        for (int b2 = 0; b2 < 4; ++b2) {                   // 64 weights: 4 words in a row are words h, h + 4, h + 8, h + 12
            uint4 z[CT][4];
#pragma unroll
            for (int i = 0; i < CT; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) z[i][j] = q[i][(r*4 + b2)*32 + j];
            const auto word = [&](int i, int h, int j) { const uint4 &u = z[i][j]; return h == 0 ? u.x : h == 1 ? u.y : h == 2 ? u.z : u.w; };
#if DS4_AMD_TILES
#pragma unroll
#else
#pragma unroll 1                                          // two copies of this body take the compiler ten minutes
#endif
            for (int b = 0; b < 2; ++b) {                  // 32 of them
                float2 y[CT]; int c[CT][CELLS];
#pragma unroll
                for (int i = 0; i < CT; ++i) {
                    y[i] = s[i][(r*8 + b2*2 + b)*8];
#pragma unroll
                    for (int l = 0; l < CELLS; ++l) c[i][l] = 0;
                }
                const auto flush = [&](int k) {
                    float f[CELLS];
#if DS4_AMD_TILES
                    const float4 *const g = (const float4 *)&S[k][r0 + 8*side];
                    const float4 g0 = g[0], g1 = g[1];
                    f[0] = g0.x; f[1] = g0.y; f[2] = g0.z; f[3] = g0.w; f[4] = g1.x; f[5] = g1.y; f[6] = g1.z; f[7] = g1.w;
#else
#pragma unroll
                    for (int l = 0; l < CELLS; ++l) f[l] = S[k][r0 + l];
#endif
#pragma unroll
                    for (int i = 0; i < CT; ++i)
#pragma unroll
                        for (int l = 0; l < CELLS; ++l) { acc[i][l] = fmaf((float)c[i][l]*f[l], y[i].x, acc[i][l]); c[i][l] = 0; }
                };
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int k = 2*b + h;                 // 16 weights, group k of the 64
#if DS4_AMD_TILES
                    const uint32_t *const wr = (const uint32_t *)(W + (r0 + (lane & 15))*IQ_ROW + 64*b2 + 16*k);
                    ds4_amd::side_i8 A;
                    if constexpr (ds4_amd::SIDE_WORDS == 4) { const uint4 u = *(const uint4 *)wr; A[0] = u.x; A[1] = u.y; A[2] = u.z; A[3] = u.w; }
                    else { const uint2 u = *(const uint2 *)(wr + 2*side); A[0] = u.x; A[1] = u.y; }
#pragma unroll
                    for (int i = 0; i < CT; ++i) {
                        ds4_amd::side_i8 B;
                        if constexpr (ds4_amd::SIDE_WORDS == 4) { B[0] = word(i, k, 0); B[1] = word(i, k, 1); B[2] = word(i, k, 2); B[3] = word(i, k, 3); }
                        else { B[0] = side ? word(i, k, 2) : word(i, k, 0); B[1] = side ? word(i, k, 3) : word(i, k, 1); }
                        ds4_amd::mma(reinterpret_cast<ds4_amd::tile_i32 &>(c[i]), A, B);
                    }
#else
#pragma unroll
                    for (int l = 0; l < CELLS; ++l) {
                        const uint4 u = *(const uint4 *)(W + (r0 + l)*IQ_ROW + 64*b2 + 16*k);
                        int &n = c[0][l];
                        n = dp(u.x, word(0, k, 0), n); n = dp(u.y, word(0, k, 1), n); n = dp(u.z, word(0, k, 2), n); n = dp(u.w, word(0, k, 3), n);
                    }
#endif
                    if constexpr (t::HALF) flush(4*b2 + k);
                }
                if constexpr (!t::HALF) flush(2*b2 + b);
                if constexpr (with_min(TY))
#pragma unroll
                    for (int l = 0; l < CELLS; ++l) {
                        const float m = S[8 + 2*b2 + b][ds4_amd::tile_place(row(l))];
#pragma unroll
                        for (int i = 0; i < CT; ++i) acc[i][l] = fmaf(m, y[i].y, acc[i][l]);
                    }
            }
        }
        __syncthreads();
    }
    }
    const auto mine = [&](int i) { const int c = at + column(i); return !none && column(i) < NC && c >= b0 && c < b1; };
    if constexpr (UP == -1) {
#pragma unroll
        for (int i = 0; i < CT; ++i) if (mine(i)) {
            const int d = a.dst[at + column(i)], tok = d/9, rank = d - tok*9;
            const float f = (rank < 8 ? a.weight[(int64_t)tok*8 + rank] : 1.0f/(1.0f + expf(-a.gate[tok])))*4294967296.0f;
            unsigned long long *const o = (unsigned long long *)a.sum + (int64_t)tok*a.rows + tile*32;
#pragma unroll
            for (int l = 0; l < CELLS; ++l) atomicAdd(o + row(l), (unsigned long long)__float2ll_rn(acc[i][l]*f));
        }
    } else if constexpr (UP == 0) {
#pragma unroll
        for (int i = 0; i < CT; ++i) if (mine(i)) {
            const int c = at + column(i);
            float *const o = a.out + ((int64_t)(a.dst ? a.dst[c] : c) + part*a.n)*a.rows + tile*32;
#pragma unroll
            for (int l = 0; l < CELLS; ++l) o[row(l)] = acc[i][l];
        }
    } else {
        float *const F = (float *)W;                       // [column][row]
#pragma unroll
        for (int i = 0; i < CT; ++i) if (!none && column(i) < NC)
#pragma unroll
            for (int l = 0; l < CELLS; ++l) F[column(i)*32 + row(l)] = UP == 2 ? silu(gate[UP == 2 ? i : 0][l])*acc[i][l] : act(acc[i][l], a.clamp);
        __syncthreads();
        for (int c = warp; c < NC && at + c < b1; c += 8) {
            if (at + c < b0) continue;
            const float v = F[c*32 + lane];
            float m = UP == 2 ? fabsf(v) : v;
#pragma unroll
            for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
            const float r = m > 0.0f ? 127.0f/m : 0.0f, d = m*(1.0f/127.0f);
            const int k = tile*32 + lane;
            a.out8[tiled_word(at + c, k >> 2, a.rows)*4 + (k & 3)] = (int8_t)__float2int_rn(v*r);
            if (lane == 0) a.outs[tiled_scale(at + c, tile, a.rows)] = make_float2(d, 0.0f);
        }
    }
}
