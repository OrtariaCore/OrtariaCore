// `halves` of cuda/mistral5/iq_half.cuh on RDNA3 and RDNA4: BF16 matrices as halves, sums in FP32.  Included by that file, inside its
// namespace.  8 waves: 4 tiles of 16 rows by 2 of the 2*NT tiles of 16 columns.  RDNA2 never launches it (m5iq_half).
template <int NT>
static __global__ void __launch_bounds__(256) halves(const batch_args a, const float *x) {
#if DS4_AMD_TILES
    constexpr int NC = NT*32, RB = 32*m5r_bytes_dev(M5R_BF16);
    const int e = blockIdx.y, tile = (a.across ? blockIdx.z : blockIdx.x)*2, b0 = a.bounds ? a.bounds[e] : 0, b1 = a.bounds ? a.bounds[e + 1] : a.n;
    const int at = (b0 & ~7) + (a.across ? blockIdx.x : blockIdx.z)*NC;
    if (at >= b1 || b0 >= b1) return;
    __shared__ __align__(16) uint8_t W[64*IQ_ROW];          // 128 halves of 64 rows
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wm = warp & 1, nt = warp >> 1;      // the decoding: 32 rows, 32 of the 128 weights
    const int rt = warp & 3, ct = warp >> 2;                // the products
    const uint64_t one = (uint64_t)(a.cols/256)*RB;         // 32 rows
    const int id = a.xmap ? a.xmap[e] : e;
    const char *const w = (a.addr ? a.addr[id] + a.off : a.w + (uint64_t)id*a.stride) + tile*one + (wm ? one : 0);
    const bool two = tile*32 + 32 < a.rows;                 // the last tile may have 32 rows
    const bool there = !wm || two, none = (rt >= 2 && !two) || at + ct*16 >= b1;
    const float *y[NT]; float unit[NT];                      // of a column: the power of two that brings its largest value to 1 .. 2
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        const int c = min(at + (ct + 2*i)*16 + (lane & 15), a.n - 1);
        y[i] = x + (int64_t)c*a.cols;
        const float2 *const s = a.s + (int64_t)(c >> 3)*(a.cols/4) + (c & 7);
        float m = 0.0f;
        if (!none) for (int b = lane >> 4; b < a.cols/32; b += 2) m = fmaxf(m, s[b*8].x);
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 16));
        const int ex = min(max((int)(__float_as_uint(m*127.0f) >> 23), 8), 253);
        unit[i] = __uint_as_float((uint32_t)(254 - ex) << 23);
    }
    ds4_amd::tile_f32 acc[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int l = 0; l < 8; ++l) acc[i].x[l] = 0.0f;
    const auto pair = [](float p, float q) { return bits(__floats2half2_rn(p, q)); };
    for (int s = 0; s < a.cols/128; ++s) {                  // 128 weights of the rows
        if (there) {
            uint4 *const o = (uint4 *)(W + (wm*32 + lane)*IQ_ROW + nt*64);
            const uint4 *const z = (const uint4 *)(w + (s >> 1)*(uint64_t)RB) + ((s & 1)*16 + nt*4)*32 + lane;
            const auto cv = [&](uint32_t v) { return pair(__uint_as_float(v << 16)*IQ_HALF_UNIT, __uint_as_float(v & 0xFFFF0000u)*IQ_HALF_UNIT); };
#pragma unroll
            for (int h = 0; h < 4; ++h) { const uint4 p = z[h*32]; o[h] = make_uint4(cv(p.x), cv(p.y), cv(p.z), cv(p.w)); }
        }
        __syncthreads();
        if (!none) {
            const int first = ds4_amd::half_first(lane);
            const uint32_t *const W0 = (const uint32_t *)(W + (rt*16 + (lane & 15))*IQ_ROW) + first;
#pragma unroll
            for (int k = 0; k < 8; ++k) {                   // 16 weights
                union { uint4 u[ds4_amd::HALF_WORDS/4]; ds4_amd::side_f16 v; } A;
#pragma unroll
                for (int j = 0; j < ds4_amd::HALF_WORDS/4; ++j) A.u[j] = ((const uint4 *)(W0 + 8*k))[j];
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    union { uint32_t u[ds4_amd::HALF_WORDS]; ds4_amd::side_f16 v; } B;
#pragma unroll
                    for (int j = 0; j < ds4_amd::HALF_WORDS/2; ++j) {
                        const float4 v = ((const float4 *)(y[i] + s*128 + k*16 + 2*first))[j];
                        B.u[2*j] = pair(v.x*unit[i], v.y*unit[i]); B.u[2*j + 1] = pair(v.z*unit[i], v.w*unit[i]);
                    }
                    ds4_amd::mma(acc[i], A.v, B.v);
                }
            }
        }
        __syncthreads();
    }
    if (none) return;
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        const int c = at + (ct + 2*i)*16 + (lane & 15);
        if (c < b0 || c >= b1) continue;
        const float u = 1.0f/(unit[i]*IQ_HALF_UNIT);        // a power of two
        float *const o = a.out + (int64_t)(a.dst ? a.dst[c] : c)*a.rows + tile*32 + rt*16;
#pragma unroll
        for (int l = 0; l < 8; ++l) o[ds4_amd::tile_row(l, lane)] = acc[i].x[l]*u;
    }
#endif
}
