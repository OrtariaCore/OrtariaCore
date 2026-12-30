/* Qwen3.8 Flash Next. Included by ds4_cuda.cu so model residency, streams
 * and temporary allocations have the same lifetime as the other CUDA paths. */

#include "ds4_qwen4_vision.h"

#include "cuda/qwen4/qx.h"
#include "cuda/qwen4/draft.h"
#include "cuda/qwen4/rewind.h"
#include "cuda/mistral5/iq.h"
#include "cuda/mistral5/pack.h"
namespace qwen4_cuda {

__device__ __forceinline__ float sum(float x);
__device__ __forceinline__ float sigmoid(float x);
template<unsigned TYPE>
__device__ __forceinline__ float dot(const char *row, const float *x, unsigned n,
        const uint64_t *grid = NULL, const uint8_t *signs = NULL);
__device__ float injection(const float *inj, unsigned hc, unsigned stream);

struct rope_args { float freq[32], scale; unsigned nrot; };
static float rope_freq[32];
static float rope_scale = 1;
static bool rope_set;

/* The caches of Qwen4: a key or a value of D numbers is D halves, or in 8 bits D/32 half scales, then D int8.  The raw
 * indexer keys are a row of floats a position, or a ring that holds a chunk and the block it starts in. */
static bool k_q8, v_q8, ik_ring;
static uint64_t kv_bytes(bool q8, unsigned D) { return q8 ? D + D/16 : D*2; }
static uint32_t ik_rows(const ds4_gpu_tensor *t, unsigned D) { return ik_ring ? (uint32_t)(t->bytes/((uint64_t)D*4)) : UINT_MAX; }

/* The numbers of a lane, side by side: lane*(D/32) + i */
template<unsigned D>
__device__ __forceinline__ void q8_load(float (&v)[D / 32], const __half *cache, uint64_t row) {
    const unsigned lane = threadIdx.x & 31, n = D / 32;
    const char *const p = (const char *)cache + row * (D + D / 16);
    const float d = __half2float(((const __half *)p)[lane * n / 32]);
    const signed char *const q = (const signed char *)p + D / 16 + lane * n;
    if (n == 8) {
        const int2 w = *(const int2 *)q;
#pragma unroll
        for (unsigned i = 0; i < n; i++) v[i] = d * (float)(signed char)((i < 4 ? w.x : w.y) >> 8 * (i & 3));
    } else
#pragma unroll
        for (unsigned i = 0; i < n; i++) v[i] = d * (float)q[i];
}
/* One warp writes a row of D numbers, lane + 32*i in v[i] */
__device__ __forceinline__ void q8_store(__half *cache, uint64_t row, const float *v, unsigned D) {
    const unsigned lane = threadIdx.x & 31;
    char *const p = (char *)cache + row * (D + D / 16);
    for (unsigned i = 0; i < D / 32; i++) {
        float m = fabsf(v[i]);
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const __half h = __float2half_rn(m * (1.0f / 127.0f));
        const float d = __half2float(h), r = d > 0 ? 1.0f / d : 0.0f;
        ((signed char *)p)[D / 16 + lane + 32 * i] = (signed char)max(-127, min(127, __float2int_rn(v[i] * r)));
        if (!lane) ((__half *)p)[i] = h;
    }
}

static rope_args rope(unsigned nrot, float base) {
    rope_args r = {};
    r.nrot = nrot;
    r.scale = rope_set ? rope_scale : 1;
    for (unsigned i = 0; i < nrot / 2; i++)
        r.freq[i] = rope_set ? rope_freq[i] : powf(base, -2.0f * i / nrot);
    return r;
}

__device__ void apply_rope(float *row, const uint32_t *pos, rope_args r) {
    const unsigned i = threadIdx.x;
    if (i < r.nrot / 2) {
        const float theta = (float)pos[i % 3] * r.freq[i];
        const float c = cosf(theta) * r.scale, s = sinf(theta) * r.scale;
        const float a = row[i], b = row[i + r.nrot / 2];
        row[i] = a * c - b * s;
        row[i + r.nrot / 2] = a * s + b * c;
    }
    __syncwarp();
}

/* A decoded pass whose attention reads every key may keep its launches in a graph: the position is then a number on the
 * card, `at` in the kernels below, NULL when the argument holds it. */
static unsigned *live_cell = NULL;
static bool live_on = false;
static unsigned live_rows = 0;
__global__ void set_live(unsigned *cell, unsigned pos) { *cell = pos; }
static const unsigned *live() { return live_on ? live_cell : NULL; }

template<bool KQ8, bool VQ8>
__global__ void attn_prep(float *qout, float *gate, __half *kc, __half *vc,
        float *iqout, float *ikc, const float *qg, const float *kp, const float *vp,
        const float *iq, const float *ik, const uint32_t *pos3,
        const float *gq, const float *gk, const float *giq,
        unsigned H, unsigned Hkv, unsigned D, unsigned Hi, unsigned Di,
        const unsigned *at, unsigned pos0, float eps, rope_args rp, unsigned ring) {
    const unsigned slot = blockIdx.x, t = blockIdx.y, pos = (at ? *at : pos0) + t, lane = threadIdx.x;
    __shared__ float row[256];
    if (slot == H + Hkv + Hi) {
        for (unsigned i = lane; i < Di; i += 32) ikc[(uint64_t)(pos % ring) * Di + i] = ik[(uint64_t)t * Di + i];
        return;
    }
    const bool isq = slot < H, isk = !isq && slot < H + Hkv;
    const unsigned h = isq ? slot : isk ? slot - H : slot - H - Hkv;
    const unsigned dim = isq || isk ? D : Di;
    const float *src = isq ? qg + ((uint64_t)t * H + h) * 2 * D :
                      isk ? kp + ((uint64_t)t * Hkv + h) * D : iq + ((uint64_t)t * Hi + h) * Di;
    const float *gamma = isq ? gq : isk ? gk : giq;
    const unsigned npt = dim / 32;
    float ss = 0;
    for (unsigned i = 0; i < npt; i++) { const float v = src[lane * npt + i]; ss += v * v; }
    const float inv = rsqrtf(sum(ss) / dim + eps);
    for (unsigned i = lane; i < dim; i += 32) row[i] = src[i] * inv * gamma[i];
    __syncwarp();
    apply_rope(row, pos3 + (uint64_t)pos * 4, rp);
    if ((KQ8 || VQ8) && isk) {
        const uint64_t to = (uint64_t)pos * Hkv + h;
        float k[8], v[8];
        for (unsigned i = 0; i < npt && i < 8; i++) { k[i] = row[lane + 32 * i]; v[i] = vp[((uint64_t)t * Hkv + h) * D + lane + 32 * i]; }
        if (KQ8) q8_store(kc, to, k, D);
        else for (unsigned i = 0; i < npt && i < 8; i++) kc[to * D + lane + 32 * i] = __float2half_rn(k[i]);
        if (VQ8) q8_store(vc, to, v, D);
        else for (unsigned i = 0; i < npt && i < 8; i++) vc[to * D + lane + 32 * i] = __float2half_rn(v[i]);
        return;
    }
    for (unsigned i = lane; i < dim; i += 32) {
        if (isq) {
            qout[((uint64_t)t * H + h) * D + i] = row[i];
            gate[((uint64_t)t * H + h) * D + i] = src[D + i];
        } else if (isk) {
            kc[((uint64_t)pos * Hkv + h) * D + i] = __float2half_rn(row[i]);
            vc[((uint64_t)pos * Hkv + h) * D + i] = __float2half_rn(vp[((uint64_t)t * Hkv + h) * D + i]);
        } else iqout[((uint64_t)t * Hi + h) * Di + i] = row[i];
    }
}

__global__ void block_key(__half *out, const float *ik, const uint32_t *pos3,
        const float *gamma, const unsigned *at, unsigned block0, unsigned rows, unsigned ratio, unsigned D, float eps, rope_args rp, unsigned ring) {
    const unsigned b = (at ? *at / ratio : block0) + blockIdx.x, lane = threadIdx.x, npt = D / 32;
    if (at && b >= (*at + rows) / ratio) return;             /* not complete yet */
    __shared__ float row[128];
    float ss = 0, v[4];
    for (unsigned i = 0; i < npt; i++) {
        float a = 0;
        for (unsigned t = 0; t < ratio; t++) a += ik[(uint64_t)((b * ratio + t) % ring) * D + lane * npt + i];
        v[i] = a / ratio;
        ss += v[i] * v[i];
    }
    const float inv = rsqrtf(sum(ss) / D + eps);
    for (unsigned i = 0; i < npt; i++) row[lane * npt + i] = v[i] * inv * gamma[lane * npt + i];
    __syncwarp();
    apply_rope(row, pos3 + (uint64_t)b * ratio * 4, rp);
    for (unsigned i = lane; i < D; i += 32) out[(uint64_t)b * D + i] = __float2half_rn(row[i]);
}

__global__ void idx_score(float *out, const float *q, const __half *key,
        unsigned N, unsigned H, unsigned D, unsigned pos0, unsigned ratio) {
    const unsigned b = blockIdx.x * 4 + threadIdx.x / 32, t = blockIdx.y, lane = threadIdx.x & 31;
    if (b >= N) return;
    float score = 0;
    if (b >= (pos0 + t + 1) / ratio) score = -3e38f;
    else for (unsigned h = 0; h < H; h++) {
        float a = 0;
        for (unsigned i = lane; i < D; i += 32)
            a += q[((uint64_t)t * H + h) * D + i] * __half2float(key[(uint64_t)b * D + i]);
        score += fmaxf(sum(a), 0);
    }
    if (!lane) out[(uint64_t)t * N + b] = score;
}

/* The scores of a prompt by the tensor cores, tiles of 16 tokens and 32 keys.  The keys are halves already; a query is a
 * half and a residual 4096 times smaller, so a score has the precision of the FP32 kernel. */
__global__ void idx_score_mm(float *out, const float *q, const __half *key,
        unsigned T, unsigned N, unsigned H, unsigned pos0, unsigned ratio) {
#if __CUDA_ARCH__ >= 800
    const unsigned D = 128, tid = threadIdx.x, lane = tid & 31, warp = tid / 32, t0 = blockIdx.y * 16;
    __shared__ __align__(32) __half qh[4][16][136], ql[4][16][136], kv[32][136];
    __shared__ float qs[4][16];
    for (unsigned r = warp; r < 64; r += 4) {
        const unsigned h = r / 16, row = r % 16;
        const bool live = h < H && t0 + row < T;
        float v[4], mx = 0;
#pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            v[i] = live ? q[((uint64_t)(t0 + row) * H + h) * D + lane * 4 + i] : 0;
            mx = fmaxf(mx, fabsf(v[i]));
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const int e = mx > 0 ? max(-120, min(120, (int)((__float_as_uint(mx) >> 23) & 255) - 127)) : 0;
        const float inv = ldexpf(1, -e);
        if (!lane) qs[h][row] = ldexpf(1, e);
#pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            const float x = v[i] * inv;
            const __half a = __float2half_rn(x);
            qh[h][row][lane * 4 + i] = a;
            ql[h][row][lane * 4 + i] = __float2half_rn((x - __half2float(a)) * 4096);
        }
    }
    for (unsigned b0 = blockIdx.x * 32; b0 < N; b0 += gridDim.x * 32) {
        __syncthreads();                                     /* the tile before is no longer read */
        for (unsigned i = tid * 8; i < 32 * D; i += 128 * 8) {
            const unsigned r = i / D, b = b0 + r;
            tt_cp_async_16B(&kv[r][i % D], key + (uint64_t)(b < N ? b : 0) * D + i % D, b < N);
        }
        tt_cp_async_commit();
        tt_cp_async_wait_group<0>();
        __syncthreads();
        float hi[4][4] = {}, lo[4][4] = {};
#pragma unroll
        for (unsigned k = 0; k < D; k += 16) {
            uint32_t b[2];
            tt_ldmatrix_x2(b, &kv[warp * 8 + lane % 8][k + ((lane % 16) / 8) * 8]);
#pragma unroll
            for (unsigned h = 0; h < 4; h++) if (h < H) {
                uint32_t ah[4], al[4];
                tt_ldmatrix_x4(ah, &qh[h][lane % 16][k + (lane / 16) * 8]);
                tt_ldmatrix_x4(al, &ql[h][lane % 16][k + (lane / 16) * 8]);
                tt_mma_m16n8k16_f16_f32(hi[h], ah, b);
                tt_mma_m16n8k16_f16_f32(lo[h], al, b);
            }
        }
#pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            const unsigned r = tt_mma_c_i(lane, i), t = t0 + r, b = b0 + warp * 8 + tt_mma_c_j(lane, i);
            if (t >= T || b >= N) continue;
            float score = 0;
#pragma unroll
            for (unsigned h = 0; h < 4; h++) if (h < H) score += fmaxf((hi[h][i] + lo[h][i] * 0x1p-12f) * qs[h][r], 0);
            out[(uint64_t)t * N + b] = b >= (pos0 + t + 1) / ratio ? -3e38f : score;
        }
    }
#endif
}

__global__ void tile_max(unsigned *out, const float *scores, unsigned N, unsigned tiles) {
    const unsigned tile = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (tile >= tiles) return;
    unsigned v = 0;
    for (unsigned i = tile * 8; i < min(N, tile * 8 + 8); i++)
        v = max(v, __float_as_uint(fmaxf(scores[(uint64_t)t * N + i], 0)));
    out[(uint64_t)t * tiles + tile] = v;
}

#include "ds4_qwen4_index.cuh"

__global__ void idx_expand(int *out, unsigned *count, const int *blocks,
        unsigned K, unsigned ratio, unsigned pos0, unsigned stride) {
    const unsigned t = blockIdx.x, pos = pos0 + t, tail = (pos + 1) / ratio * ratio;
    for (unsigned i = threadIdx.x; i < K * ratio; i += blockDim.x)
        out[(uint64_t)t * stride + i] = blocks[(uint64_t)t * K + i / ratio] * ratio + i % ratio;
    for (unsigned i = tail + threadIdx.x; i <= pos; i += blockDim.x)
        out[(uint64_t)t * stride + K * ratio + i - tail] = i;
    if (!threadIdx.x) count[t] = K * ratio + pos + 1 - tail;
}

template<unsigned D, bool KQ8, bool VQ8>
__global__ void attention(float *out, float *partial, const float *q, const float *gate,
        const __half *kc, const __half *vc, const int *sel, const unsigned *counts,
        unsigned H, unsigned Hkv, const unsigned *at, unsigned pos0, unsigned stride, bool sparse,
        unsigned splits, unsigned per, float scale) {
    if (at) pos0 = *at;
    const unsigned h = blockIdx.x * 4 + threadIdx.x / 32, t = blockIdx.y, split = blockIdx.z;
    if (h >= H) return;
    const unsigned lane = threadIdx.x & 31, kh = h / (H / Hkv), n = sparse ? counts[t] : pos0 + t + 1;
    if (!per) per = max(16u, (n + 63) / 64);                 /* from the keys of this token only: the same bits alone and in a block */
    const unsigned kfirst = KQ8 ? lane * (D / 32) : lane, kstep = KQ8 ? 1 : 32;  // the numbers of this lane, in the query and the keys,
    const unsigned first = VQ8 ? lane * (D / 32) : lane, step = VQ8 ? 1 : 32;    // then in the values and what comes out
    float qv[D / 32], acc[D / 32] = {}, m = -3e38f, denom = 0;
    for (unsigned i = 0; i < D / 32; i++) qv[i] = q[((uint64_t)t * H + h) * D + kfirst + kstep * i] * scale;
    for (unsigned j = split * per; j < min(n, (split + 1) * per); j++) {
        const unsigned p = sparse ? (unsigned)sel[(uint64_t)t * stride + j] : j;
        if (p > pos0 + t) continue;
        float score = 0, x[D / 32];
        if (KQ8) {
            q8_load<D>(x, kc, (uint64_t)p * Hkv + kh);
            for (unsigned i = 0; i < D / 32; i++) score += qv[i] * x[i];
        } else for (unsigned i = 0; i < D / 32; i++) score += qv[i] * __half2float(kc[((uint64_t)p * Hkv + kh) * D + lane + 32 * i]);
        score = sum(score);
        const float nm = fmaxf(m, score), correction = expf(m - nm), w = expf(score - nm);
        denom = denom * correction + w;
        if (VQ8) {
            q8_load<D>(x, vc, (uint64_t)p * Hkv + kh);
            for (unsigned i = 0; i < D / 32; i++) acc[i] = acc[i] * correction + w * x[i];
        } else for (unsigned i = 0; i < D / 32; i++) acc[i] = acc[i] * correction + w * __half2float(vc[((uint64_t)p * Hkv + kh) * D + lane + 32 * i]);
        m = nm;
    }
    if (splits == 1) {
        for (unsigned i = 0; i < D / 32; i++) {
            const uint64_t p = ((uint64_t)t * H + h) * D + first + step * i;
            out[p] = (denom > 0 ? acc[i] / denom : 0) * sigmoid(gate[p]);
        }
    } else {
        float *dst = partial + (((uint64_t)t * H + h) * splits + split) * (D + 2);
        if (!lane) { dst[0] = m; dst[1] = denom; }
        for (unsigned i = 0; i < D / 32; i++) dst[2 + first + step * i] = acc[i];
    }
}

__global__ void attn_merge(float *out, const float *partial, const float *gate,
        unsigned H, unsigned D, unsigned splits) {
    const unsigned h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    if (d >= D) return;
    const float *p = partial + ((uint64_t)t * H + h) * splits * (D + 2);
    float m = -3e38f, denom = 0, acc = 0;
    #pragma unroll 8
    for (unsigned s = 0; s < splits; s++) m = fmaxf(m, p[s * (D + 2)]);
    #pragma unroll 8
    for (unsigned s = 0; s < splits; s++) {
        const float *row = p + s * (D + 2);
        const float w = row[1] > 0 ? expf(row[0] - m) : 0;
        denom += row[1] * w; acc += row[2 + d] * w;
    }
    const uint64_t i = ((uint64_t)t * H + h) * D + d;
    out[i] = (denom > 0 ? acc / denom : 0) * sigmoid(gate[i]);
}

/* The heads in a KV group share the same selected keys. Keep their output
 * accumulators in registers and use tensor cores for both products. Scaled
 * residual components retain the fine part of the FP32 queries/probabilities;
 * K and V are already half, so neither requires further rounding. */
__device__ __forceinline__ void q8_halves(__half (*kv)[264], const __half *cache, const unsigned *positions, unsigned Hkv, unsigned kh) {   // 256 threads: 32 rows of 256
    int2 w[4]; float d[4];
#pragma unroll
    for (unsigned n = 0; n < 4; n++) {
        const unsigned i = threadIdx.x * 8 + n * 2048, p = positions[i / 256], c = i % 256;
        w[n] = make_int2(0, 0); d[n] = 0;
        if (p != UINT_MAX) {
            const char *const row = (const char *)cache + ((uint64_t)p * Hkv + kh) * 272;
            d[n] = __half2float(((const __half *)row)[c / 32]);
            w[n] = *(const int2 *)(row + 16 + c);
        }
    }
#pragma unroll
    for (unsigned n = 0; n < 4; n++) {
        const unsigned i = threadIdx.x * 8 + n * 2048;
        __half *const to = &kv[i / 256][i % 256];
#pragma unroll
        for (unsigned k = 0; k < 8; k++) to[k] = __float2half_rn(d[n] * (float)(signed char)((k < 4 ? w[n].x : w[n].y) >> 8 * (k & 3)));
    }
}

template<bool KQ8, bool VQ8>
__global__ void attention_group(float *out, const float *q, const float *gate,
        const __half *kc, const __half *vc, const int *sel, const unsigned *counts,
        unsigned H, unsigned Hkv, unsigned pos0, unsigned stride, bool sparse, float scale) {
#if __CUDA_ARCH__ >= 800
    const unsigned D = 256, tid = threadIdx.x, lane = tid&31, warp = tid/32;
    const unsigned t = blockIdx.y, kh = blockIdx.x, group = H/Hkv;
    const unsigned qr = tid/16, col = tid%16, h = kh*group+qr;
    const unsigned n = sparse ? counts[t] : pos0+t+1;
    __shared__ __align__(32) __half qh[16][264], ql[16][264], kv[32][264];
    union Scores { float part[2][16][32]; __half prob[2][16][40]; };
    __shared__ __align__(32) Scores scores;
    __shared__ float qs[16], max_score[16], denom[16], correction[16];
    __shared__ unsigned positions[32];
    float mx = 0;
    for (unsigned d = col; d < D; d += 16)
        if (qr < group) mx = fmaxf(mx,fabsf(q[((uint64_t)t*H+h)*D+d]*scale));
    for (unsigned off = 8; off; off /= 2) mx = fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,off,16));
    const int exp = mx > 0 ? max(-120,min(120,(int)((__float_as_uint(mx)>>23)&255)-127)) : 0;
    const float inv = ldexpf(1,-exp);
    if (!col) { qs[qr] = ldexpf(1,exp); max_score[qr] = -3e38f; denom[qr] = 0; }
    for (unsigned d = col; d < D; d += 16) {
        const float v = qr < group ? q[((uint64_t)t*H+h)*D+d]*scale*inv : 0;
        qh[qr][d] = __float2half_rn(v);
        ql[qr][d] = __float2half_rn((v-__half2float(qh[qr][d]))*4096);
    }
    float result[4][4] = {};
    __syncthreads();
    for (unsigned j0 = 0; j0 < n; j0 += 32) {
        if (tid < 32) {
            const unsigned j = j0+tid;
            const unsigned p = j < n ? (sparse ? (unsigned)sel[(uint64_t)t*stride+j] : j) : UINT_MAX;
            positions[tid] = p <= pos0+t ? p : UINT_MAX;
        }
        __syncthreads();
        if (KQ8) q8_halves(kv,kc,positions,Hkv,kh);
        else {
            for (unsigned i = tid*8; i < 32*D; i += 256*8) {
                const unsigned r = i/D, d = i%D, p = positions[r];
                tt_cp_async_16B(&kv[r][d],kc+((uint64_t)(p == UINT_MAX ? 0 : p)*Hkv+kh)*D+d,p != UINT_MAX);
            }
            tt_cp_async_commit();
            tt_cp_async_wait_group<0>();
        }
        __syncthreads();
        float hi[4] = {}, lo[4] = {};
        const unsigned split = warp/4, key0 = (warp%4)*8;
        for (unsigned k = split*128; k < (split+1)*128; k += 16) {
            uint32_t ah[4], al[4], b[2];
            tt_ldmatrix_x4(ah,&qh[lane%16][k+(lane/16)*8]);
            tt_ldmatrix_x4(al,&ql[lane%16][k+(lane/16)*8]);
            tt_ldmatrix_x2(b,&kv[key0+lane%8][k+((lane%16)/8)*8]);
            tt_mma_m16n8k16_f16_f32(hi,ah,b);
            tt_mma_m16n8k16_f16_f32(lo,al,b);
        }
        #pragma unroll
        for (unsigned i = 0; i < 4; i++)
            scores.part[split][tt_mma_c_i(lane,i)][key0+tt_mma_c_j(lane,i)] = hi[i]+lo[i]*0x1p-12f;
        __syncthreads();
        float prob[2], peak = max_score[qr];
        #pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            const unsigned key = col+i*16;
            prob[i] = positions[key] != UINT_MAX ?
                (scores.part[0][qr][key]+scores.part[1][qr][key])*qs[qr] : -3e38f;
            peak = fmaxf(peak,prob[i]);
        }
        for (unsigned off = 8; off; off /= 2) peak = fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,off,16));
        const float old = expf(max_score[qr]-peak);
        float total = 0;
        #pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            prob[i] = positions[col+i*16] != UINT_MAX ? expf(prob[i]-peak) : 0;
            total += prob[i];
        }
        for (unsigned off = 8; off; off /= 2) total += __shfl_xor_sync(0xffffffff,total,off,16);
        __syncthreads();
        if (!col) {
            correction[qr] = old;
            max_score[qr] = peak;
            denom[qr] = denom[qr]*old+total;
        }
        #pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            const __half p = __float2half_rn(prob[i]);
            scores.prob[0][qr][col+i*16] = p;
            scores.prob[1][qr][col+i*16] = __float2half_rn((prob[i]-__half2float(p))*4096);
        }
        if (VQ8) q8_halves(kv,vc,positions,Hkv,kh);
        else {
            for (unsigned i = tid*8; i < 32*D; i += 256*8) {
                const unsigned r = i/D, d = i%D, p = positions[r];
                tt_cp_async_16B(&kv[r][d],vc+((uint64_t)(p == UINT_MAX ? 0 : p)*Hkv+kh)*D+d,p != UINT_MAX);
            }
            tt_cp_async_commit();
            tt_cp_async_wait_group<0>();
        }
        __syncthreads();
        #pragma unroll
        for (unsigned tile = 0; tile < 4; tile++) {
            float hi[4] = {}, lo[4] = {};
            #pragma unroll
            for (unsigned k = 0; k < 32; k += 16) {
                uint32_t ah[4], al[4], b[2];
                tt_ldmatrix_x4(ah,&scores.prob[0][lane%16][k+(lane/16)*8]);
                tt_ldmatrix_x4(al,&scores.prob[1][lane%16][k+(lane/16)*8]);
                tt_ldmatrix_x2_trans(b,&kv[k+lane%16][warp*32+tile*8]);
                tt_mma_m16n8k16_f16_f32(hi,ah,b);
                tt_mma_m16n8k16_f16_f32(lo,al,b);
            }
            #pragma unroll
            for (unsigned i = 0; i < 4; i++) result[tile][i] =
                result[tile][i]*correction[tt_mma_c_i(lane,i)]+(hi[i]+lo[i]*0x1p-12f);
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned tile = 0; tile < 4; tile++) {
        #pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            const unsigned r = tt_mma_c_i(lane,i), d = warp*32+tile*8+tt_mma_c_j(lane,i);
            if (r < group) {
                const uint64_t dst = ((uint64_t)t*H+kh*group+r)*D+d;
                out[dst] = (denom[r] > 0 ? result[tile][i]/denom[r] : 0)*sigmoid(gate[dst]);
            }
        }
    }
#endif
}

/* attention_group for K and V both in 8 bits, the same bits out of it.  Four bytes become four exact halves in four operations and
 * a product of two halves is rounded once, as d * q was; a thread asks for its values together with its keys, and for the places
 * of the next 32 keys one round ahead, so three waits for the memory become one. */
__device__ __forceinline__ void q8_expand(__half *to, int4 w, __half d) {   /* 16 bytes, 16 B aligned in both */
    const half2 dd = __halves2half2(d,d), less = __halves2half2(__float2half(1152.f),__float2half(1152.f));      /* b + 128 is the mantissa of 1024 */
    const auto two = [&](uint32_t x, uint32_t pick) { const uint32_t u = __byte_perm(x ^ 0x80808080u,0x64646464u,pick); const half2 r = __hmul2(__hsub2(*(const half2 *)&u,less),dd); return *(const uint32_t *)&r; };
    ((uint4 *)to)[0] = make_uint4(two(w.x,0x4140u),two(w.x,0x4342u),two(w.y,0x4140u),two(w.y,0x4342u));
    ((uint4 *)to)[1] = make_uint4(two(w.z,0x4140u),two(w.z,0x4342u),two(w.w,0x4140u),two(w.w,0x4342u));
}
__global__ void attention_ahead(float *out, const float *q, const float *gate,
        const __half *kc, const __half *vc, const int *sel, const unsigned *counts,
        unsigned H, unsigned Hkv, unsigned pos0, unsigned stride, bool sparse, float scale) {
#if __CUDA_ARCH__ >= 800
    const unsigned D = 256, tid = threadIdx.x, lane = tid&31, warp = tid/32;
    const unsigned t = blockIdx.y, kh = blockIdx.x, group = H/Hkv;
    const unsigned qr = tid/16, col = tid%16, h = kh*group+qr;
    const unsigned n = sparse ? counts[t] : pos0+t+1;
    __shared__ __align__(32) __half qh[16][264], ql[16][264], kv[32][264];
    union Scores { float part[2][16][32]; __half prob[2][16][40]; };
    __shared__ __align__(32) Scores scores;
    __shared__ float qs[16], max_score[16], denom[16], correction[16];
    __shared__ bool there[2][32];                            /* of this round and of the next one */
    const unsigned mine = tid/16, at = tid%16*16;            /* 16 bytes of the keys mine and mine + 16 */
    const auto place = [&](unsigned j) { const unsigned p = j < n ? (sparse ? (unsigned)sel[(uint64_t)t*stride+j] : j) : UINT_MAX; return p <= pos0+t ? p : UINT_MAX; };
    float mx = 0;
    for (unsigned d = col; d < D; d += 16)
        if (qr < group) mx = fmaxf(mx,fabsf(q[((uint64_t)t*H+h)*D+d]*scale));
    for (unsigned off = 8; off; off /= 2) mx = fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,off,16));
    const int exp = mx > 0 ? max(-120,min(120,(int)((__float_as_uint(mx)>>23)&255)-127)) : 0;
    const float inv = ldexpf(1,-exp);
    if (!col) { qs[qr] = ldexpf(1,exp); max_score[qr] = -3e38f; denom[qr] = 0; }
    for (unsigned d = col; d < D; d += 16) {
        const float v = qr < group ? q[((uint64_t)t*H+h)*D+d]*scale*inv : 0;
        qh[qr][d] = __float2half_rn(v);
        ql[qr][d] = __float2half_rn((v-__half2float(qh[qr][d]))*4096);
    }
    float result[4][4] = {};
    unsigned p0 = place(mine), p1 = place(mine+16);
    if (!at) { there[0][mine] = p0 != UINT_MAX; there[0][mine+16] = p1 != UINT_MAX; }
    __syncthreads();
    for (unsigned j0 = 0; j0 < n; j0 += 32) {
        const bool *const on = there[j0/32&1];
        int4 kw[2], vw[2]; __half kd[2], vd[2];
        #pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            const unsigned p = i ? p1 : p0;
            kw[i] = vw[i] = make_int4(0,0,0,0); kd[i] = vd[i] = __float2half(0.f);
            if (p != UINT_MAX) {
                const uint64_t row = ((uint64_t)p*Hkv+kh)*272;
                const char *const k = (const char *)kc+row, *const v = (const char *)vc+row;
                kd[i] = ((const __half *)k)[at/32]; kw[i] = *(const int4 *)(k+16+at);
                vd[i] = ((const __half *)v)[at/32]; vw[i] = *(const int4 *)(v+16+at);
            }
        }
        if (j0+32 < n) {
            p0 = place(j0+32+mine); p1 = place(j0+48+mine);
            bool *const next = there[(j0/32+1)&1];
            if (!at) { next[mine] = p0 != UINT_MAX; next[mine+16] = p1 != UINT_MAX; }
        }
        q8_expand(&kv[mine][at],kw[0],kd[0]); q8_expand(&kv[mine+16][at],kw[1],kd[1]);
        __syncthreads();
        float hi[4] = {}, lo[4] = {};
        const unsigned split = warp/4, key0 = (warp%4)*8;
        for (unsigned k = split*128; k < (split+1)*128; k += 16) {
            uint32_t ah[4], al[4], b[2];
            tt_ldmatrix_x4(ah,&qh[lane%16][k+(lane/16)*8]);
            tt_ldmatrix_x4(al,&ql[lane%16][k+(lane/16)*8]);
            tt_ldmatrix_x2(b,&kv[key0+lane%8][k+((lane%16)/8)*8]);
            tt_mma_m16n8k16_f16_f32(hi,ah,b);
            tt_mma_m16n8k16_f16_f32(lo,al,b);
        }
        #pragma unroll
        for (unsigned i = 0; i < 4; i++)
            scores.part[split][tt_mma_c_i(lane,i)][key0+tt_mma_c_j(lane,i)] = hi[i]+lo[i]*0x1p-12f;
        __syncthreads();
        float prob[2], peak = max_score[qr];
        #pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            const unsigned key = col+i*16;
            prob[i] = on[key] ?
                (scores.part[0][qr][key]+scores.part[1][qr][key])*qs[qr] : -3e38f;
            peak = fmaxf(peak,prob[i]);
        }
        for (unsigned off = 8; off; off /= 2) peak = fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,off,16));
        const float old = expf(max_score[qr]-peak);
        float total = 0;
        #pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            prob[i] = on[col+i*16] ? expf(prob[i]-peak) : 0;
            total += prob[i];
        }
        for (unsigned off = 8; off; off /= 2) total += __shfl_xor_sync(0xffffffff,total,off,16);
        __syncthreads();
        if (!col) {
            correction[qr] = old;
            max_score[qr] = peak;
            denom[qr] = denom[qr]*old+total;
        }
        #pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            const __half p = __float2half_rn(prob[i]);
            scores.prob[0][qr][col+i*16] = p;
            scores.prob[1][qr][col+i*16] = __float2half_rn((prob[i]-__half2float(p))*4096);
        }
        q8_expand(&kv[mine][at],vw[0],vd[0]); q8_expand(&kv[mine+16][at],vw[1],vd[1]);
        __syncthreads();
        #pragma unroll
        for (unsigned tile = 0; tile < 4; tile++) {
            float hi[4] = {}, lo[4] = {};
            #pragma unroll
            for (unsigned k = 0; k < 32; k += 16) {
                uint32_t ah[4], al[4], b[2];
                tt_ldmatrix_x4(ah,&scores.prob[0][lane%16][k+(lane/16)*8]);
                tt_ldmatrix_x4(al,&scores.prob[1][lane%16][k+(lane/16)*8]);
                tt_ldmatrix_x2_trans(b,&kv[k+lane%16][warp*32+tile*8]);
                tt_mma_m16n8k16_f16_f32(hi,ah,b);
                tt_mma_m16n8k16_f16_f32(lo,al,b);
            }
            #pragma unroll
            for (unsigned i = 0; i < 4; i++) result[tile][i] =
                result[tile][i]*correction[tt_mma_c_i(lane,i)]+(hi[i]+lo[i]*0x1p-12f);
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned tile = 0; tile < 4; tile++) {
        #pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            const unsigned r = tt_mma_c_i(lane,i), d = warp*32+tile*8+tt_mma_c_j(lane,i);
            if (r < group) {
                const uint64_t dst = ((uint64_t)t*H+kh*group+r)*D+d;
                out[dst] = (denom[r] > 0 ? result[tile][i]/denom[r] : 0)*sigmoid(gate[dst]);
            }
        }
    }
#endif
}

/* The prompts, two tokens to a block of threads.  attention_ahead has 8 rows of queries for the 16 its products can take; here the
 * two neighbours t and t + 1 (an even position and the next one, whatever the chunk) fill them, and the keys and the values that
 * both read are fetched and widened once.  When all the keys are read the bits are those of attention_ahead.  With a choice of keys the block goes through those of
 * either token in the order of the text, a row passes over those of its neighbour: other rounds of 32, so the sums are rounded
 * elsewhere, by about 1e-7.  LOW: queries and weights in two halves, 22 bits, as before; without it in one, 11 bits. */
enum { PAIR_FIRST = 1u << 30, PAIR_SECOND = 1u << 31, PAIR_AT = PAIR_FIRST - 1 };
/* The keys of either token of a pair, in order, with who reads each */
__global__ void attention_union(unsigned *list, unsigned *counts, const int *sel, const unsigned *n, unsigned T, unsigned pos0, unsigned stride, unsigned words) {
    extern __shared__ uint32_t bits[];                       /* words of the first token, then of the second */
    __shared__ unsigned totals[8];
    const unsigned tid = threadIdx.x;
    for (unsigned i = tid; i < 2 * words; i += 256) bits[i] = 0;
    __syncthreads();
    #pragma unroll
    for (unsigned who = 0; who < 2; who++) {
        const int t = (int)(2 * blockIdx.x + who) - (int)(pos0 & 1);
        if (t < 0 || t >= (int)T) continue;
        const unsigned m = min(n[t], stride);
        for (unsigned j = tid; j < m; j += 256) {
            const unsigned p = (unsigned)sel[(uint64_t)t * stride + j];
            if (p <= pos0 + t) atomicOr(bits + who * words + p / 32, 1u << (p & 31));
        }
    }
    __syncthreads();
    const unsigned part = (words + 255) / 256, a = min(words, tid * part), b = min(words, a + part);
    unsigned mine = 0;
    for (unsigned i = a; i < b; i++) mine += __popc(bits[i] | bits[words + i]);
    unsigned at = idx_prefix(mine, totals);
    if (tid == 255) counts[blockIdx.x] = at + mine;
    unsigned *const out = list + (uint64_t)blockIdx.x * 2 * stride;
    for (unsigned i = a; i < b; i++) {
        const uint32_t x = bits[i], y = bits[words + i];
        for (uint32_t u = x | y; u; u &= u - 1) {
            const unsigned k = __ffs(u) - 1;
            out[at++] = (i * 32 + k) | (x >> k & 1 ? PAIR_FIRST : 0u) | (y >> k & 1 ? PAIR_SECOND : 0u);
        }
    }
}
template<bool LOW>
__global__ void attention_pair(float *out, const float *q, const float *gate,
        const __half *kc, const __half *vc, const unsigned *list, const unsigned *counts,
        unsigned H, unsigned Hkv, unsigned T, unsigned pos0, unsigned stride, bool sparse, float scale) {
#if __CUDA_ARCH__ >= 800
    enum { PARTS = LOW ? 2 : 1 };
    const unsigned D = 256, tid = threadIdx.x, lane = tid&31, warp = tid/32;
    const unsigned kh = blockIdx.x, group = H/Hkv;           /* at most 8 */
    const unsigned qr = tid/16, col = tid%16, who = qr/8;
    const int t0 = (int)(2*blockIdx.y)-(int)(pos0&1);        /* the first token, -1 or the second T: nobody */
    const bool first = t0 >= 0, second = t0+1 < (int)T;
    const auto row_of = [&](unsigned r, uint64_t &at) {
        if (r%8 >= group || !(r/8 ? second : first)) return false;
        at = ((uint64_t)(t0+(int)(r/8))*H+kh*group+r%8)*D; return true;
    };
    const unsigned last = pos0+(unsigned)(second ? t0+1 : t0);
    const unsigned n = sparse ? counts[blockIdx.y] : last+1;
    __shared__ __align__(32) __half qv[PARTS][16][264], kv[32][264];
    union Scores { float part[2][16][32]; __half prob[2][16][40]; };
    __shared__ __align__(32) Scores scores;
    __shared__ float qs[16], max_score[16], denom[16], correction[16];
    __shared__ uint8_t there[2][32];                         /* of this round and of the next one: who reads the key */
    const unsigned mine = tid/16, at = tid%16*16;            /* 16 bytes of the keys mine and mine + 16 */
    const auto place = [&](unsigned j) {                     /* no reader: no key */
        if (j >= n) return 0u;
        if (sparse) return list[(uint64_t)blockIdx.y*2*stride+j];
        return j | (first && j <= pos0+(unsigned)t0 ? (unsigned)PAIR_FIRST : 0u) | (second && j <= last ? (unsigned)PAIR_SECOND : 0u);
    };
    uint64_t from = 0;
    const bool row = row_of(qr,from);
    float mx = 0;
    if (row) for (unsigned d = col; d < D; d += 16) mx = fmaxf(mx,fabsf(q[from+d]*scale));
    for (unsigned off = 8; off; off /= 2) mx = fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,off,16));
    const int exp = mx > 0 ? max(-120,min(120,(int)((__float_as_uint(mx)>>23)&255)-127)) : 0;
    const float inv = ldexpf(1,-exp);
    if (!col) { qs[qr] = ldexpf(1,exp); max_score[qr] = -3e38f; denom[qr] = 0; }
    for (unsigned d = col; d < D; d += 16) {
        const float v = row ? q[from+d]*scale*inv : 0;
        const __half h = __float2half_rn(v);
        qv[0][qr][d] = h;
        if (LOW) qv[PARTS-1][qr][d] = __float2half_rn((v-__half2float(h))*4096);
    }
    float result[4][4] = {};
    unsigned p0 = place(mine), p1 = place(mine+16);
    if (!at) { there[0][mine] = (uint8_t)(p0>>30); there[0][mine+16] = (uint8_t)(p1>>30); }
    __syncthreads();
    for (unsigned j0 = 0; j0 < n; j0 += 32) {
        const uint8_t *const on = there[j0/32&1];
        int4 kw[2], vw[2]; __half kd[2], vd[2];
        #pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            const unsigned p = i ? p1 : p0;
            kw[i] = vw[i] = make_int4(0,0,0,0); kd[i] = vd[i] = __float2half(0.f);
            if (p>>30) {
                const uint64_t line = ((uint64_t)(p&PAIR_AT)*Hkv+kh)*272;
                const char *const k = (const char *)kc+line, *const v = (const char *)vc+line;
                kd[i] = ((const __half *)k)[at/32]; kw[i] = *(const int4 *)(k+16+at);
                vd[i] = ((const __half *)v)[at/32]; vw[i] = *(const int4 *)(v+16+at);
            }
        }
        if (j0+32 < n) {
            p0 = place(j0+32+mine); p1 = place(j0+48+mine);
            uint8_t *const next = there[(j0/32+1)&1];
            if (!at) { next[mine] = (uint8_t)(p0>>30); next[mine+16] = (uint8_t)(p1>>30); }
        }
        q8_expand(&kv[mine][at],kw[0],kd[0]); q8_expand(&kv[mine+16][at],kw[1],kd[1]);
        __syncthreads();
        {
            float s[PARTS][4] = {};
            const unsigned split = warp/4, key0 = (warp%4)*8;
            for (unsigned k = split*128; k < (split+1)*128; k += 16) {
                uint32_t a[4], b[2];
                tt_ldmatrix_x2(b,&kv[key0+lane%8][k+((lane%16)/8)*8]);
                #pragma unroll
                for (unsigned x = 0; x < PARTS; x++) {
                    tt_ldmatrix_x4(a,&qv[x][lane%16][k+(lane/16)*8]);
                    tt_mma_m16n8k16_f16_f32(s[x],a,b);
                }
            }
            #pragma unroll
            for (unsigned i = 0; i < 4; i++)
                scores.part[split][tt_mma_c_i(lane,i)][key0+tt_mma_c_j(lane,i)] = LOW ? s[0][i]+s[PARTS-1][i]*0x1p-12f : s[0][i];
        }
        __syncthreads();
        float prob[2], peak = max_score[qr];
        bool seen[2];
        #pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            const unsigned key = col+i*16;
            seen[i] = on[key]>>who&1;
            prob[i] = seen[i] ? (scores.part[0][qr][key]+scores.part[1][qr][key])*qs[qr] : -3e38f;
            peak = fmaxf(peak,prob[i]);
        }
        for (unsigned off = 8; off; off /= 2) peak = fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,off,16));
        const float old = expf(max_score[qr]-peak);
        float total = 0;
        #pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            prob[i] = seen[i] ? expf(prob[i]-peak) : 0;
            total += prob[i];
        }
        for (unsigned off = 8; off; off /= 2) total += __shfl_xor_sync(0xffffffff,total,off,16);
        __syncthreads();
        if (!col) {
            correction[qr] = old;
            max_score[qr] = peak;
            denom[qr] = denom[qr]*old+total;
        }
        #pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            const __half p = __float2half_rn(prob[i]);
            scores.prob[0][qr][col+i*16] = p;
            if (LOW) scores.prob[1][qr][col+i*16] = __float2half_rn((prob[i]-__half2float(p))*4096);
        }
        q8_expand(&kv[mine][at],vw[0],vd[0]); q8_expand(&kv[mine+16][at],vw[1],vd[1]);
        __syncthreads();
        {
            float s[4][PARTS][4] = {};                       /* the weights are read once for the four tiles */
            #pragma unroll
            for (unsigned k = 0; k < 32; k += 16) {
                uint32_t a[PARTS][4], b[2];
                #pragma unroll
                for (unsigned x = 0; x < PARTS; x++) tt_ldmatrix_x4(a[x],&scores.prob[x][lane%16][k+(lane/16)*8]);
                #pragma unroll
                for (unsigned tile = 0; tile < 4; tile++) {
                    tt_ldmatrix_x2_trans(b,&kv[k+lane%16][warp*32+tile*8]);
                    #pragma unroll
                    for (unsigned x = 0; x < PARTS; x++) tt_mma_m16n8k16_f16_f32(s[tile][x],a[x],b);
                }
            }
            #pragma unroll
            for (unsigned tile = 0; tile < 4; tile++)
                #pragma unroll
                for (unsigned i = 0; i < 4; i++) result[tile][i] =
                    result[tile][i]*correction[tt_mma_c_i(lane,i)]+(LOW ? s[tile][0][i]+s[tile][PARTS-1][i]*0x1p-12f : s[tile][0][i]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned tile = 0; tile < 4; tile++) {
        #pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            const unsigned r = tt_mma_c_i(lane,i), d = warp*32+tile*8+tt_mma_c_j(lane,i);
            uint64_t to;
            if (row_of(r,to)) out[to+d] = (denom[r] > 0 ? result[tile][i]/denom[r] : 0)*sigmoid(gate[to+d]);
        }
    }
#endif
}

#ifdef __HIP_PLATFORM_AMD__
#include "rocm/qwen4_attention_amd.cuh"
#define attention_pair attention_tiles                       /* their arguments are the same */
static bool tiles_here(void) { return ds4_amd::generation() >= 11; }
#endif

static bool tensor(const ds4_gpu_tensor *t, uint64_t bytes) {
    return t && t->ptr && bytes <= t->bytes;
}

static uint64_t row_bytes(uint32_t type, uint64_t n) {
    switch (type) {
    case 0: return n * 4;
    case 1: case 30: return n * 2;
    case 2: return n % 32 ? 0 : n / 32 * 18;
    case 8: return n % 32 ? 0 : n / 32 * 34;
    case 39: return n % 32 ? 0 : n / 32 * 17;
    case 10: return n % 256 ? 0 : n / 256 * 84;
    case 11: return n % 256 ? 0 : n / 256 * 110;
    case 12: return n % 256 ? 0 : n / 256 * 144;
    case 16: return n % 256 ? 0 : n / 256 * 66;
    default: return 0;
    }
}

static const char *weight(const void *map, uint64_t size, uint64_t off, uint64_t bytes) {
    if (!map || !bytes || off > size || bytes > size - off) return NULL;
    if (qx_active()) {
        const void *w = qx_find(map, off, bytes, NULL);
        if (!w) fprintf(stderr, "ds4: Qwen4 packed: no plain weights at %llu (%llu bytes)\n", (unsigned long long)off, (unsigned long long)bytes);
        return (const char *)w;
    }
    return cuda_resolve_weight_ptr(map, off, bytes, 0, "Qwen weights");
}

static int launched(void) { return cuda_ok(cudaGetLastError(), "Qwen kernel"); }

/* Room for the lists of the pairs, kept from one call to the next: 2 MiB for 256 rows */
static unsigned *pair_lists;
static uint64_t pair_room;
static bool pair_place(uint64_t bytes) {
    if (bytes <= pair_room) return true;
    if (pair_lists) { cudaDeviceSynchronize(); cudaFree(pair_lists); pair_lists = NULL; pair_room = 0; }
    if (cudaMalloc(&pair_lists, bytes) != cudaSuccess) { pair_lists = NULL; (void)cudaGetLastError(); return false; }
    pair_room = bytes;
    return true;
}
/* 0: not for this call, the caller goes on with the kernel before it; 1: launched; -1: refused by the card */
static int attention_pairs(bool low, float *out, const float *q, const float *gate, const __half *kc, const __half *vc, const int *sel, const unsigned *n,
        unsigned T, unsigned H, unsigned Hkv, unsigned pos0, unsigned stride, bool sparse, float scale) {
    const unsigned pairs = ((pos0 & 1) + T + 1) / 2, words = (pos0 + T + 31) / 32;
    if (H / Hkv > 8 || (uint64_t)pos0 + T > PAIR_AT) return 0;
    if (sparse) {
#ifdef __HIP_PLATFORM_AMD__
        enum { MOST = (64 << 10) - 8 * 4 };                  /* a Radeon block has 64 KiB, `totals` included: 262016 places */
#else
        enum { MOST = 96 << 10 };                            /* of a block on the cards of this family: 393216 places */
#endif
        static const bool wide = cudaFuncSetAttribute(attention_union, cudaFuncAttributeMaxDynamicSharedMemorySize, MOST) == cudaSuccess ||
                                 ((void)cudaGetLastError(), false);      /* refused: not an error of the launch below */
        const uint64_t bits = (uint64_t)words * 8, lists = (uint64_t)pairs * 2 * stride;
        if (bits > (wide ? MOST : 40 << 10) || !pair_place((lists + pairs) * 4)) return 0;
        attention_union<<<pairs, 256, bits, cuda_decode_stream()>>>(pair_lists, pair_lists + lists, sel, n, T, pos0, stride, words);
        if (!launched()) return -1;
    }
    const unsigned *const list = sparse ? pair_lists : NULL, *const counts = sparse ? pair_lists + (uint64_t)pairs * 2 * stride : NULL;
    (low ? attention_pair<true> : attention_pair<false>)<<<dim3(Hkv, pairs), 256, 0, cuda_decode_stream()>>>(out, q, gate, kc, vc, list, counts, H, Hkv, T, pos0, stride, sparse, scale);
    return launched() ? 1 : -1;
}

__device__ __forceinline__ float sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

__device__ __forceinline__ float block_sum(float x, float *shared) {
    x = sum(x);
    if (!(threadIdx.x & 31)) shared[threadIdx.x / 32] = x;
    __syncthreads();
    float result = 0;
    for (unsigned i = 0; i < blockDim.x / 32; i++) result += shared[i];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float sigmoid(float x) {
    const float e = expf(-fabsf(x));
    return x >= 0 ? 1.0f / (1.0f + e) : e / (1.0f + e);
}

__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }
__device__ __forceinline__ float softplus(float x) {
    return x > 20 ? x : x < -20 ? expf(x) : log1pf(expf(x));
}

/* These readers preserve the GGUF values, including padded Q2_K down rows.
 * Templates remove unused formats from each matrix kernel. */
template<unsigned TYPE>
__device__ __forceinline__ float value(const char *row, unsigned i,
        const uint64_t *grid_table = NULL, const uint8_t *sign_table = NULL) {
    if (TYPE == 0) return ((const float *)row)[i];
    if (TYPE == 1) return __half2float(((const __half *)row)[i]);
    if (TYPE == 30) return __bfloat162float(((const __nv_bfloat16 *)row)[i]);
    if (TYPE == 8) {
        const char *b = row + (i / 32) * 34;
        return __half2float(*(const __half *)b) * (float)((const int8_t *)b)[2 + i % 32];
    }
    if (TYPE == 2) {
        const uint8_t *b = (const uint8_t *)row + (i / 32) * 18;
        return __half2float(*(const __half *)b) *
            (float)((int)((b[2 + i % 16] >> (4 * (i % 32 / 16))) & 15) - 8);
    }
    if (TYPE == 39) {
        const uint8_t *b = (const uint8_t *)row + (i / 32) * 17;
        const unsigned q = (b[1 + i % 16] >> (4 * (i % 32 / 16))) & 15;
        const float levels[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
        const float scale = b[0] == 0 ? 0x1p-127f : __uint_as_float((unsigned)b[0] << 23);
        return (q & 8 ? -levels[q & 7] : levels[q & 7]) * scale;
    }
    if (TYPE == 10) {
        const cuda_block_q2_K *b = (const cuda_block_q2_K *)row + i / 256;
        const unsigned j = i % 256, sc = b->scales[j / 16];
        const unsigned q = (b->qs[j / 128 * 32 + j % 32] >> (2 * (j % 128 / 32))) & 3;
        return dev_f16_to_f32(b->d) * (sc & 15) * q - dev_f16_to_f32(b->dmin) * (sc >> 4);
    }
    if (TYPE == 11) {
        /* Q3_K (110 B / 256): hmask[32] qs[64] scales[12] f16 d, ggml layout. */
        const uint8_t *b = (const uint8_t *)row + (i / 256) * 110;
        const unsigned j = i % 256, n = j / 128, sh = (j % 128) / 32, l = j % 32;
        const unsigned is = n * 8 + sh * 2 + l / 16;
        const uint8_t *sc = b + 96;
        const unsigned lo = is < 8 ? (sc[is] & 15u) : (sc[is - 8] >> 4);
        const unsigned hi = (sc[8 + (is & 3u)] >> (2u * (is / 4u))) & 3u;
        const int q = (int)((b[32 + n * 32 + l] >> (2u * sh)) & 3u) -
                      ((b[l] >> (n * 4u + sh)) & 1u ? 0 : 4);
        return __half2float(*(const __half *)(b + 108)) * (float)((int)(lo | (hi << 4)) - 32) * (float)q;
    }
    if (TYPE == 12) {
        const cuda_block_q4_K *b = (const cuda_block_q4_K *)row + i / 256;
        const unsigned j = i % 256, group = j / 32;
        unsigned sc, mn;
        if (group < 4) { sc = b->scales[group] & 63; mn = b->scales[group + 4] & 63; }
        else {
            sc = (b->scales[group + 4] & 15) | ((b->scales[group - 4] >> 6) << 4);
            mn = (b->scales[group + 4] >> 4) | ((b->scales[group] >> 6) << 4);
        }
        const unsigned q = (b->qs[j / 64 * 32 + j % 32] >> (4 * (group & 1))) & 15;
        return dev_f16_to_f32(b->d) * sc * q - dev_f16_to_f32(b->dmin) * mn;
    }
    if (TYPE == 16) {
        const cuda_block_iq2_xxs *b = (const cuda_block_iq2_xxs *)row + i / 256;
        const unsigned j = i % 256, group = j / 32, sub = j % 32 / 8;
        const uint16_t *p = b->qs + group * 4;
        const unsigned grid_ids = (unsigned)p[0] | ((unsigned)p[1] << 16);
        const unsigned signs_scale = (unsigned)p[2] | ((unsigned)p[3] << 16);
        const unsigned gi = (grid_ids >> (8 * sub)) & 255, si = (signs_scale >> (7 * sub)) & 127;
        const uint64_t grid = grid_table ? grid_table[gi] : cuda_iq2xxs_grid[gi];
        const unsigned signs = sign_table ? sign_table[si] : cuda_ksigns_iq2xs[si];
        float v = (float)((grid >> (8 * (j & 7))) & 255);
        if (signs & (1u << (j & 7))) v = -v;
        return dev_f16_to_f32(b->d) * (.5f + (signs_scale >> 28)) * .25f * v;
    }
    return 0;
}

__device__ __forceinline__ float scalar(const char *row, unsigned i, unsigned type) {
    switch (type) {
    case 0: return value<0>(row, i);
    case 1: return value<1>(row, i);
    case 2: return value<2>(row, i);
    case 8: return value<8>(row, i);
    case 30: return value<30>(row, i);
    case 39: return value<39>(row, i);
    /* K-quant embedding rows (e.g. Mistral 5 token_embd in Q4_K / Q3_K). */
    case 10: return value<10>(row, i);
    case 11: return value<11>(row, i);
    case 12: return value<12>(row, i);
    default: return 0;
    }
}

template<unsigned TYPE>
__device__ __forceinline__ float4 value4(const char *row, unsigned i,
        const uint64_t *grid_table, const uint8_t *sign_table) {
    float4 out;
    float *v = (float *)&out;
    if (TYPE == 1) {
        const uint2 bits = *(const uint2 *)(row+i*2);
        const float2 a = __half22float2(*(__half2 *)&bits.x), b = __half22float2(*(__half2 *)&bits.y);
        out = make_float4(a.x,a.y,b.x,b.y);
    } else if (TYPE == 30) {
        const uint2 bits = *(const uint2 *)(row+i*2);
        out = make_float4(__uint_as_float(bits.x << 16), __uint_as_float(bits.x & 0xffff0000u),
                          __uint_as_float(bits.y << 16), __uint_as_float(bits.y & 0xffff0000u));
    } else if (TYPE == 0) {
        out = *(const float4 *)(row+i*4);
    } else if (TYPE == 8) {
        const char *b = row+(i/32)*34;
        const float scale = __half2float(*(const __half *)b);
        const uint16_t *q = (const uint16_t *)(b+2+i%32);
        out = make_float4((float)(int8_t)q[0]*scale,(float)(int8_t)(q[0]>>8)*scale,
                         (float)(int8_t)q[1]*scale,(float)(int8_t)(q[1]>>8)*scale);
    } else if (TYPE == 39) {
        const uint8_t *b = (const uint8_t *)row+(i/32)*17;
        const float scale = b[0] == 0 ? 0x1p-127f : __uint_as_float((unsigned)b[0]<<23);
        unsigned packed;
        memcpy(&packed,b+1+i%16,4);
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            const unsigned q = (packed>>(k*8+(i%32/16)*4))&15, mag = q&7;
            const float level = mag < 2 ? .5f*mag : __uint_as_float(((mag/2+126)<<23)|((mag&1)<<22));
            v[k] = (q&8 ? -level : level)*scale;
        }
    } else if (TYPE == 16) {
        const cuda_block_iq2_xxs *b = (const cuda_block_iq2_xxs *)row+i/256;
        const unsigned j = i%256, sub = (j%32)/8;
        const uint16_t *p = b->qs+(j/32)*4;
        const unsigned ids = (unsigned)p[0]|((unsigned)p[1]<<16);
        const unsigned ss = (unsigned)p[2]|((unsigned)p[3]<<16);
        const uint64_t grid = grid_table[(ids>>(8*sub))&255];
        const unsigned signs = sign_table[(ss>>(7*sub))&127];
        const float scale = dev_f16_to_f32(b->d)*(.5f+(ss>>28))*.25f;
        /* Apply four signs before conversion. IQ2's nonzero magnitudes keep
         * the packed negations from carrying into neighboring bytes. */
        const unsigned offset = j&7;
        const unsigned bits = (((signs>>offset)&15)*0x00204081u)&0x01010101u;
        const unsigned packed = (((unsigned)(grid>>(8*offset)))^(bits*255u))+bits;
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            v[k] = scale*(float)(int8_t)(packed>>(8*k));
        }
    } else if (TYPE == 10 || TYPE == 12) {
        const unsigned j = i%256;
        unsigned sc, mn, qs, shift;
        float d, dm;
        if (TYPE == 10) {
            const cuda_block_q2_K *b = (const cuda_block_q2_K *)row+i/256;
            const unsigned s = b->scales[j/16];
            sc = s&15; mn = s>>4;
            d = dev_f16_to_f32(b->d); dm = dev_f16_to_f32(b->dmin);
            qs = *(const unsigned *)(b->qs+(j/128)*32+j%32);
            shift = 2*((j%128)/32);
        } else {
            const cuda_block_q4_K *b = (const cuda_block_q4_K *)row+i/256;
            const unsigned group = j/32;
            if (group < 4) { sc = b->scales[group]&63; mn = b->scales[group+4]&63; }
            else {
                sc = (b->scales[group+4]&15)|((b->scales[group-4]>>6)<<4);
                mn = (b->scales[group+4]>>4)|((b->scales[group]>>6)<<4);
            }
            d = dev_f16_to_f32(b->d); dm = dev_f16_to_f32(b->dmin);
            qs = *(const unsigned *)(b->qs+(j/64)*32+j%32);
            shift = 4*(group&1);
        }
        const float scale = d*sc, offset = dm*mn;
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) v[k] = scale*((qs>>(8*k+shift))&(TYPE == 10 ? 3 : 15))-offset;
    } else {
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) v[k] = value<TYPE>(row,i+k,grid_table,sign_table);
    }
    return out;
}

static uint64_t expert_row_bytes(unsigned type, unsigned K) {
    if (type == 10 && K % 32) return 0;
    return row_bytes(type, type == 10 ? ((uint64_t)K + 255) / 256 * 256 : K);
}

__global__ void router(int *selected, float *weights, const float *logits,
        const float *x, const char *gate, float *shared_gate,
        unsigned NE, unsigned NS, unsigned K, unsigned type) {
    const unsigned t = blockIdx.x, tid = threadIdx.x;
    __shared__ float p[512], maxima[256], red[32];
    __shared__ unsigned ids[256];
    float mx = -FLT_MAX;
    for (unsigned e = tid; e < NE; e += 256) mx = fmaxf(mx, logits[(uint64_t)t * NE + e]);
    maxima[tid] = mx;
    __syncthreads();
    for (unsigned stride = 128; stride; stride /= 2) {
        if (tid < stride) maxima[tid] = fmaxf(maxima[tid], maxima[tid + stride]);
        __syncthreads();
    }
    mx = maxima[0];
    float ps = 0;
    for (unsigned e = tid; e < NE; e += 256) { p[e] = expf(logits[(uint64_t)t * NE + e] - mx); ps += p[e]; }
    const float total = block_sum(ps, red);
    for (unsigned e = tid; e < NE; e += 256) p[e] /= total;
    if (K) {
        float v = 0;
        for (unsigned i = tid; i < K; i += 256) v += scalar(gate, i, type) * x[(uint64_t)t * K + i];
        v = block_sum(v, red);
        if (!tid) shared_gate[t] = v;
    }
    __syncthreads();
    for (unsigned s = 0; s < NS; s++) {
        float best = -1;
        unsigned id = UINT_MAX;
        for (unsigned e = tid; e < NE; e += 256) if (p[e] > best) { best = p[e]; id = e; }
        maxima[tid] = best; ids[tid] = id;
        __syncthreads();
        for (unsigned stride = 128; stride; stride /= 2) {
            if (tid < stride && (maxima[tid + stride] > maxima[tid] ||
                (maxima[tid + stride] == maxima[tid] && ids[tid + stride] < ids[tid]))) {
                maxima[tid] = maxima[tid + stride]; ids[tid] = ids[tid + stride];
            }
            __syncthreads();
        }
        if (!tid) {
            selected[(uint64_t)t * NS + s] = ids[0];
            weights[(uint64_t)t * NS + s] = maxima[0];
            p[ids[0]] = -1;
        }
        __syncthreads();
    }
    if (tid < NS) {
        float denom = 0;
        for (unsigned s = 0; s < NS; s++) denom += weights[(uint64_t)t * NS + s];
        red[tid] = denom;
    }
    __syncthreads();
    if (tid < NS) weights[(uint64_t)t * NS + tid] /= red[tid];
}

template<unsigned TYPE, bool DOWN, bool BF16_SHARED = false>
__global__ void moe_mv(float *out, const float *x, const int *selected,
        const char *w0, const char *w1, const char *sh0, const char *sh1,
        unsigned shared_type, unsigned NE, unsigned NS, unsigned K, unsigned M,
        uint64_t rb, uint64_t srb) {
    if (BF16_SHARED) shared_type = 30;
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32, slot = blockIdx.y, t = blockIdx.z;
    __shared__ uint64_t grid_table[TYPE == 16 ? 256 : 1];
    __shared__ uint8_t sign_table[TYPE == 16 ? 128 : 1];
    if (TYPE == 16) {
        for (unsigned i = threadIdx.x; i < 256; i += blockDim.x) grid_table[i] = cuda_iq2xxs_grid[i];
        for (unsigned i = threadIdx.x; i < 128; i += blockDim.x) sign_table[i] = cuda_ksigns_iq2xs[i];
        __syncthreads();
    }
    if (row >= M) return;
    const bool shared = slot == NS;
    const unsigned stride = NS + (shared_type != UINT_MAX);
    const uint64_t pair = (uint64_t)t * stride + slot;
    const float *xt = x + (DOWN ? pair : t) * K;
    float a = 0, b = 0;
    if (shared) {
        for (unsigned i = threadIdx.x & 31; i < K; i += 32) {
            const float av = scalar(sh0 + row * srb, i, shared_type);
            /* The generic gate rounds the product before the add; its up
             * and down projections use fused multiply-add. */
            if (BF16_SHARED && !DOWN) a += __fmul_rn(av, xt[i]);
            else a += av * xt[i];
            if (!DOWN) b += scalar(sh1 + row * srb, i, shared_type) * xt[i];
        }
        a = sum(a); b = sum(b);
    } else {
        const int e = selected[(uint64_t)t * NS + slot];
        if (e >= 0 && (unsigned)e < NE) {
            const uint64_t off = ((uint64_t)e * M + row) * rb;
            if ((TYPE == 16 || TYPE == 10 || TYPE == 12 || TYPE == 39) && !((uintptr_t)xt&15)) {
                for (unsigned i = (threadIdx.x&31)*4; i < K; i += 128) {
                    const float4 xv = *(const float4 *)(xt+i);
                    const float4 av = value4<TYPE>(w0+off,i,grid_table,sign_table);
                    a += av.x*xv.x; a += av.y*xv.y; a += av.z*xv.z; a += av.w*xv.w;
                    if (!DOWN) {
                        const float4 bv = value4<TYPE>(w1+off,i,grid_table,sign_table);
                        b += bv.x*xv.x; b += bv.y*xv.y; b += bv.z*xv.z; b += bv.w*xv.w;
                    }
                }
                a = sum(a); b = sum(b);
            } else {
                a = dot<TYPE>(w0+off,xt,K,grid_table,sign_table);
                if (!DOWN) b = dot<TYPE>(w1+off,xt,K,grid_table,sign_table);
            }
        }
    }
    if (!(threadIdx.x & 31)) out[pair * M + row] = DOWN ? a : silu(a) * b;
}

static int moe_mv_dispatch(float *out, const float *x, const int *sel,
        const char *w0, const char *w1, const char *s0, const char *s1,
        unsigned type, unsigned st, unsigned NE, unsigned T, unsigned NS, unsigned K, unsigned M, bool down) {
    const uint64_t rb = expert_row_bytes(type, K), srb = row_bytes(st, K);
    const dim3 grid((M + 3) / 4, NS + (st != UINT_MAX), T);
#define QWEN_MOE_CALL(TYPE, BF16) \
    if (down) moe_mv<TYPE, true, BF16><<<grid,128,0,cuda_decode_stream()>>>(out,x,sel,w0,w1,s0,s1,st,NE,NS,K,M,rb,srb); \
    else moe_mv<TYPE, false, BF16><<<grid,128,0,cuda_decode_stream()>>>(out,x,sel,w0,w1,s0,s1,st,NE,NS,K,M,rb,srb)
#define QWEN_MOE(TYPE) case TYPE: QWEN_MOE_CALL(TYPE, false); break
    switch (type) {
    QWEN_MOE(0); QWEN_MOE(1); QWEN_MOE(2); QWEN_MOE(8); QWEN_MOE(10);
    case 12:
        /* Fold the shared expert's BF16 load into the matvec loop. */
        if (st == 30) { QWEN_MOE_CALL(12, true); }
        else { QWEN_MOE_CALL(12, false); }
        break;
    QWEN_MOE(16); QWEN_MOE(30); QWEN_MOE(39);
    default: return 0;
    }
#undef QWEN_MOE
#undef QWEN_MOE_CALL
    return launched();
}

__global__ void moe_reduce(float *out, float *R, const float *inj, const float *part,
        const float *weights, const float *gate, const float *shared,
        unsigned NS, unsigned stride, unsigned D, unsigned hc) {
    const unsigned d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    __shared__ float inject[4];
    if (threadIdx.x < hc) inject[threadIdx.x] = injection(inj + (uint64_t)t * hc * hc * 8, hc, threadIdx.x);
    __syncthreads();
    if (d >= D) return;
    float v = 0;
    for (unsigned s = 0; s < NS; s++) v += weights[(uint64_t)t * NS + s] * part[((uint64_t)t * stride + s) * D + d];
    if (gate) v += sigmoid(gate[t]) * (shared ? shared[(uint64_t)t * D + d] : part[((uint64_t)t * stride + NS) * D + d]);
    out[(uint64_t)t * D + d] = v;
    for (unsigned s = 0; s < hc; s++) R[((uint64_t)t * hc + s) * D + d] += inject[s] * v;
}

/* The experts of a prompt read layer by layer (qx_major), sums in units of 2^-32: the combine of moe_reduce. */
__global__ void major_combine(float *R, const float *inj, const long long *sum, unsigned D, unsigned hc) {
    const unsigned d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    __shared__ float inject[4];
    if (threadIdx.x < hc) inject[threadIdx.x] = injection(inj + (uint64_t)t * hc * hc * 8, hc, threadIdx.x);
    __syncthreads();
    if (d >= D) return;
    const float v = (float)sum[(uint64_t)t * D + d] * (1.0f / 4294967296.0f);
    for (unsigned s = 0; s < hc; s++) R[((uint64_t)t * hc + s) * D + d] += inject[s] * v;
}

__global__ void expert_lists(int *lists, int *counts, const int *selected,
        unsigned pairs, unsigned NE, unsigned cap) {
    __shared__ unsigned counters[512];
    for (unsigned e = threadIdx.x; e < NE; e += blockDim.x) counters[e] = 0;
    __syncthreads();
    for (unsigned p = threadIdx.x; p < pairs; p += blockDim.x) {
        const unsigned e = (unsigned)selected[p];
        if (e < NE) {
            const unsigned i = atomicAdd(counters + e, 1u);
            if (i < cap) lists[(uint64_t)e * cap + i] = p;
        }
    }
    __syncthreads();
    for (unsigned e = threadIdx.x; e < NE; e += blockDim.x) counts[e] = min(counters[e], cap);
}

/* Tiles share dequantized weights across 16 tokens without requantizing the
 * activations. Expert counts determine the work; no expert list is truncated. */
template<unsigned TYPE, bool DOWN, bool EXPERT>
__global__ void matrix(float *out, const float *x, const char *w0, const char *w1,
        const int *lists, const int *counts, unsigned T, unsigned NS, unsigned NO,
        unsigned K, unsigned M, unsigned cap, uint64_t rb) {
    const unsigned r = threadIdx.x % 16, c = threadIdx.x / 16, e = blockIdx.y;
    const unsigned row = blockIdx.x * 16 + r;
    const unsigned count = EXPERT ? (unsigned)counts[e] : T;
    __shared__ float a[16][33], b[16][33], v[16][33];
    for (unsigned t0 = blockIdx.z * 16; t0 < count; t0 += gridDim.z * 16) {
        const unsigned item = t0 + c;
        const int pair = EXPERT && item < count ? lists[(uint64_t)e * cap + item] : (int)item;
        const unsigned tok = EXPERT ? pair / NS : item, slot = EXPERT ? pair % NS : 0;
        float acc = 0, up = 0;
        for (unsigned k0 = 0; k0 < K; k0 += 32) {
            for (unsigned j = threadIdx.x; j < 16 * 32; j += 256) {
                const unsigned rr = j / 32, kk = j % 32, global_row = blockIdx.x * 16 + rr;
                const unsigned logical = k0 + kk;
                const char *wr = w0 + ((uint64_t)(EXPERT ? e : 0) * M + global_row) * rb;
                a[rr][kk] = global_row < M && logical < K ? value<TYPE>(wr, logical) : 0;
                if (EXPERT && !DOWN) {
                    const char *ur = w1 + ((uint64_t)e * M + global_row) * rb;
                    b[rr][kk] = global_row < M && logical < K ? value<TYPE>(ur, logical) : 0;
                }
                const unsigned ti = t0 + rr;
                const int pp = EXPERT && ti < count ? lists[(uint64_t)e * cap + ti] : (int)ti;
                const unsigned tt = EXPERT ? pp / NS : ti, ss = EXPERT ? pp % NS : 0;
                const uint64_t xx = DOWN && EXPERT ? (uint64_t)tt * NO + ss : tt;
                v[rr][kk] = ti < count && logical < K ? x[xx * K + logical] : 0;
            }
            __syncthreads();
            #pragma unroll
            for (unsigned k = 0; k < 32; k++) {
                acc += a[r][k] * v[c][k];
                if (EXPERT && !DOWN) up += b[r][k] * v[c][k];
            }
            __syncthreads();
        }
        if (row < M && item < count) {
            const uint64_t op = EXPERT ? (uint64_t)tok * NO + slot : item;
            out[op * M + row] = EXPERT && !DOWN ? silu(acc) * up : acc;
        }
    }
}

__global__ void expert_tiles(unsigned *prefix, const int *counts, unsigned NE, unsigned nt) {
    unsigned n = 0;
    prefix[0] = 0;
    for (unsigned e = 0; e < NE; e++) {
        n += ((unsigned)counts[e]+nt-1)/nt;
        prefix[e+1] = n;
    }
}

/* Two TF32 components retain the fine part of each FP32 operand. Keep the
 * correction products in their own accumulator: repeatedly adding them to
 * the much larger leading product loses their precision on tensor cores. */
template<unsigned TYPE>
__global__ void matrix_tc(float *out, const float *x, const char *w0,
        unsigned T, unsigned K, unsigned M, uint64_t rb) {
#if __CUDA_ARCH__ >= 800
    namespace wm = nvcuda::wmma;
    const unsigned tid = threadIdx.x, warp = tid/32, r0 = blockIdx.x*64;
    /* Padding separates the banks of adjacent rows in the TF32 fragment
     * loads. The leading planes also hold the completed output tiles. */
    __shared__ __align__(32) float ah[64][36], al[64][36];
    __shared__ __align__(32) float bh[16][36], bl[16][36];
    for (unsigned t0 = blockIdx.z*16; t0 < T; t0 += gridDim.z*16) {
        wm::fragment<wm::accumulator,16,16,8,float> acc, corr, total;
        wm::fill_fragment(acc,0);
        wm::fill_fragment(corr,0);
        wm::fill_fragment(total,0);
        for (unsigned k0 = 0; k0 < K; k0 += 32) {
            for (unsigned j = tid; j < 64*32; j += 128) {
                const unsigned r = j/32, kk = j%32, row = r0+r, col = k0+kk;
                const uint64_t off = (uint64_t)row*rb;
                const float a = row < M && col < K ? value<TYPE>(w0+off,col) : 0;
                ah[r][kk] = wm::__float_to_tf32(a);
                al[r][kk] = wm::__float_to_tf32(a-ah[r][kk]);
            }
            for (unsigned j = tid; j < 16*32; j += 128) {
                const unsigned item = t0+j/32, kk = j%32, col = k0+kk;
                const float b = item < T && col < K ? x[(uint64_t)item*K+col] : 0;
                bh[j/32][kk] = wm::__float_to_tf32(b);
                bl[j/32][kk] = wm::__float_to_tf32(b-bh[j/32][kk]);
            }
            __syncthreads();
            #pragma unroll
            for (unsigned k = 0; k < 32; k += 8) {
                wm::fragment<wm::matrix_a,16,16,8,wm::precision::tf32,wm::row_major> a, alo;
                wm::fragment<wm::matrix_b,16,16,8,wm::precision::tf32,wm::col_major> b, blo;
                wm::load_matrix_sync(a,&ah[warp*16][k],36);
                wm::load_matrix_sync(alo,&al[warp*16][k],36);
                wm::load_matrix_sync(b,&bh[0][k],36);
                wm::load_matrix_sync(blo,&bl[0][k],36);
                wm::mma_sync(corr,alo,blo,corr);
                wm::mma_sync(corr,alo,b,corr);
                wm::mma_sync(corr,a,blo,corr);
                wm::mma_sync(acc,a,b,acc);
            }
            __syncthreads();
            /* Bound tensor-core accumulation depth. CUDA FP32 adds the
             * partial sums, avoiding drift on long HC projection rows. */
            if ((k0+32)%256 == 0 || k0+32 >= K) {
                for (unsigned i = 0; i < acc.num_elements; i++) {
                    total.x[i] += acc.x[i] + corr.x[i];
                }
                wm::fill_fragment(acc,0);
                wm::fill_fragment(corr,0);
            }
        }
        wm::store_matrix_sync(&ah[warp*16][0],total,36,wm::mem_row_major);
        __syncthreads();
        for (unsigned j = tid; j < 64*16; j += 128) {
            const unsigned row = r0+j/16, item = t0+j%16;
            if (row < M && item < T) out[(uint64_t)item*M+row] = ah[j/16][j%16];
        }
        __syncthreads();
    }
#endif
}

__device__ __forceinline__ void mma_tf32(float (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

template<unsigned TYPE, bool DOWN, unsigned NC>
__global__ void matrix_reg(float *out, const float *x, const char *w0, const char *w1,
        const int *lists, const int *counts, const unsigned *tiles, unsigned NE,
        unsigned NS, unsigned NO, unsigned K, unsigned M, unsigned cap, uint64_t rb) {
#if __CUDA_ARCH__ >= 800
    const unsigned lane = threadIdx.x&31, warp = threadIdx.x/32;
    const unsigned row_tiles = (M+31)/32, job = blockIdx.x/row_tiles;
    if (job >= tiles[NE]) return;
    __shared__ uint64_t grid_table[TYPE == 16 ? 256 : 1];
    __shared__ uint8_t sign_table[TYPE == 16 ? 128 : 1];
    if (TYPE == 16) {
        for (unsigned i = threadIdx.x; i < 256; i += blockDim.x) grid_table[i] = cuda_iq2xxs_grid[i];
        for (unsigned i = threadIdx.x; i < 128; i += blockDim.x) sign_table[i] = cuda_ksigns_iq2xs[i];
        __syncthreads();
    }
    unsigned e = 0, end = NE;
    while (e < end) {
        const unsigned mid = (e+end)/2;
        if (tiles[mid+1] <= job) e = mid+1;
        else end = mid;
    }
    const unsigned count = counts[e], t0 = (job-tiles[e])*16*NC;
    const unsigned r0 = (blockIdx.x%row_tiles)*32+(warp%2)*16, c0 = t0+(warp/2)*8*NC;
    if (r0 >= M || c0 >= count) return;
    float acc[NC][4] = {}, corr[NC][4] = {}, total[NC][4] = {};
    float uacc[NC][4] = {}, ucorr[NC][4] = {}, utotal[NC][4] = {};
    const float *xp[NC];
    #pragma unroll
    for (unsigned nc = 0; nc < NC; nc++) {
        const unsigned item = c0+nc*8+lane/4;
        const unsigned pair = item < count ? lists[(uint64_t)e*cap+item] : 0;
        xp[nc] = x+(DOWN ? (uint64_t)(pair/NS)*NO+pair%NS : pair/NS)*K;
    }
    for (unsigned k0 = 0; k0 < K; k0 += 8) {
        unsigned a[4], al[4], u[4], ul[4], b[2], bl[2];
        #pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            const unsigned r = r0+lane/4+(i%2)*8, k = k0+lane%4+(i/2)*4;
            const uint64_t off = ((uint64_t)e*M+r)*rb;
            const float v = r < M && k < K ? value<TYPE>(w0+off,k,grid_table,sign_table) : 0;
            const float hi = nvcuda::wmma::__float_to_tf32(v);
            a[i] = __float_as_uint(hi);
            al[i] = __float_as_uint(nvcuda::wmma::__float_to_tf32(v-hi));
            if (!DOWN) {
                const float v = r < M && k < K ? value<TYPE>(w1+off,k,grid_table,sign_table) : 0;
                const float hi = nvcuda::wmma::__float_to_tf32(v);
                u[i] = __float_as_uint(hi);
                ul[i] = __float_as_uint(nvcuda::wmma::__float_to_tf32(v-hi));
            }
        }
        #pragma unroll
        for (unsigned nc = 0; nc < NC; nc++) {
            if (c0+nc*8 >= count) continue;
            const unsigned item = c0+nc*8+lane/4;
            #pragma unroll
            for (unsigned i = 0; i < 2; i++) {
                const unsigned k = k0+lane%4+i*4;
                const float v = item < count && k < K ? xp[nc][k] : 0;
                const float hi = nvcuda::wmma::__float_to_tf32(v);
                b[i] = __float_as_uint(hi);
                bl[i] = __float_as_uint(nvcuda::wmma::__float_to_tf32(v-hi));
            }
            mma_tf32(corr[nc],al,bl);
            mma_tf32(corr[nc],al,b);
            mma_tf32(corr[nc],a,bl);
            mma_tf32(acc[nc],a,b);
            if (!DOWN) {
                mma_tf32(ucorr[nc],ul,bl);
                mma_tf32(ucorr[nc],ul,b);
                mma_tf32(ucorr[nc],u,bl);
                mma_tf32(uacc[nc],u,b);
            }
            if ((k0+8)%256 == 0 || k0+8 >= K) {
                #pragma unroll
                for (unsigned i = 0; i < 4; i++) {
                    total[nc][i] += acc[nc][i]+corr[nc][i];
                    acc[nc][i] = corr[nc][i] = 0;
                    if (!DOWN) { utotal[nc][i] += uacc[nc][i]+ucorr[nc][i]; uacc[nc][i] = ucorr[nc][i] = 0; }
                }
            }
        }
    }
    #pragma unroll
    for (unsigned nc = 0; nc < NC; nc++) {
        #pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            const unsigned row = r0+lane/4+(i/2)*8, item = c0+nc*8+(lane%4)*2+(i%2);
            if (row < M && item < count) {
                const unsigned pair = lists[(uint64_t)e*cap+item];
                out[((uint64_t)(pair/NS)*NO+pair%NS)*M+row] = DOWN ? total[nc][i] : silu(total[nc][i])*utotal[nc][i];
            }
        }
    }
#endif
}

/* Match the half operands of the production Metal expert tiles. Products
 * accumulate in FP32; only the matrix operands are rounded to half. */
template<unsigned TYPE, bool DOWN, unsigned NT, unsigned NR = 64>
__global__ void matrix_half_tile(float *out, const float *x, const char *w0, const char *w1,
        const int *lists, const int *counts, const unsigned *tiles, unsigned NE,
        unsigned NS, unsigned NO, unsigned K, unsigned M, unsigned cap, uint64_t rb) {
#if __CUDA_ARCH__ >= 800
    namespace wm = nvcuda::wmma;
    const unsigned tid = threadIdx.x, warp = tid/32, nr = (M+NR-1)/NR, job = blockIdx.x/nr;
    if (job >= tiles[NE]) return;
    unsigned e = 0, end = NE;
    while (e < end) {
        const unsigned mid = (e+end)/2;
        if (tiles[mid+1] <= job) e = mid+1; else end = mid;
    }
    const unsigned count = counts[e], t0 = (job-tiles[e])*NT, r0 = (blockIdx.x%nr)*NR;
    const unsigned wr = warp%(NR/16), wc = warp/(NR/16);
    constexpr unsigned NC = NT/(8/(NR/16));
    union Tile {
        __half ab[(NR+(DOWN ? 0 : NR)+NT)*72];
        float c[NT][NR];
    };
    __shared__ __align__(32) Tile tile;
    __half (*a)[72] = (__half (*)[72])tile.ab;
    __half (*u)[72] = a+NR;
    __half (*b)[72] = a+NR+(DOWN ? 0 : NR);
    __shared__ uint64_t grid_table[TYPE == 16 ? 256 : 1];
    __shared__ uint8_t sign_table[TYPE == 16 ? 128 : 1];
    if (TYPE == 16) {
        for (unsigned i = tid; i < 256; i += 256) grid_table[i] = cuda_iq2xxs_grid[i];
        for (unsigned i = tid; i < 128; i += 256) sign_table[i] = cuda_ksigns_iq2xs[i];
        __syncthreads();
    }
    wm::fragment<wm::accumulator,16,16,16,float> acc[NC/16], up[NC/16];
    #pragma unroll
    for (unsigned j = 0; j < NC/16; j++) {
        wm::fill_fragment(acc[j],0);
        if (!DOWN) wm::fill_fragment(up[j],0);
    }
    for (unsigned k0 = 0; k0 < K; k0 += 64) {
        for (unsigned i = tid*4; i < NR*64; i += 256*4) {
            const unsigned row = r0+i/64, k = k0+i%64;
            const uint64_t off = ((uint64_t)e*M+row)*rb;
            const float4 av = row < M && k < K ? value4<TYPE>(w0+off,k,grid_table,sign_table) : make_float4(0,0,0,0);
            *(__half2 *)&a[i/64][i%64] = __floats2half2_rn(av.x,av.y);
            *(__half2 *)&a[i/64][i%64+2] = __floats2half2_rn(av.z,av.w);
            if (!DOWN) {
                const float4 uv = row < M && k < K ? value4<TYPE>(w1+off,k,grid_table,sign_table) : make_float4(0,0,0,0);
                *(__half2 *)&u[i/64][i%64] = __floats2half2_rn(uv.x,uv.y);
                *(__half2 *)&u[i/64][i%64+2] = __floats2half2_rn(uv.z,uv.w);
            }
        }
        /* Adjacent lanes gather four consecutive activations each. The two
         * half2 stores give WMMA the same rounded operands as scalar loads. */
        if (TYPE == 12 && !(K % 64) && !((uintptr_t)x & 15)) {
            for (unsigned i = tid * 4; i < NT * 64; i += 256 * 4) {
                const unsigned item = t0 + i / 64, k = k0 + i % 64;
                const unsigned pair = item < count ? lists[(uint64_t)e * cap + item] : 0;
                const uint64_t row = DOWN ? (uint64_t)(pair / NS) * NO + pair % NS : pair / NS;
                const float4 v = item < count ? *(const float4 *)(x + row * K + k) : make_float4(0,0,0,0);
                *(__half2 *)&b[i/64][i%64] = __floats2half2_rn(v.x,v.y);
                *(__half2 *)&b[i/64][i%64+2] = __floats2half2_rn(v.z,v.w);
            }
        } else for (unsigned i = tid; i < NT*64; i += 256) {
            const unsigned item = t0+i/64, k = k0+i%64;
            const unsigned pair = item < count ? lists[(uint64_t)e*cap+item] : 0;
            const uint64_t row = DOWN ? (uint64_t)(pair/NS)*NO+pair%NS : pair/NS;
            b[i/64][i%64] = __float2half_rn(item < count && k < K ? x[row*K+k] : 0);
        }
        __syncthreads();
        #pragma unroll
        for (unsigned k = 0; k < 64; k += 16) {
            wm::fragment<wm::matrix_a,16,16,16,__half,wm::row_major> af, uf;
            wm::load_matrix_sync(af,&a[wr*16][k],72);
            if (!DOWN) wm::load_matrix_sync(uf,&u[wr*16][k],72);
            #pragma unroll
            for (unsigned j = 0; j < NC/16; j++) {
                wm::fragment<wm::matrix_b,16,16,16,__half,wm::col_major> bf;
                wm::load_matrix_sync(bf,&b[wc*NC+j*16][k],72);
                wm::mma_sync(acc[j],af,bf,acc[j]);
                if (!DOWN) wm::mma_sync(up[j],uf,bf,up[j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned j = 0; j < NC/16; j++) {
        if (!DOWN) for (unsigned i = 0; i < acc[j].num_elements; i++)
            acc[j].x[i] = silu(acc[j].x[i])*up[j].x[i];
        /* Store each token's outputs together so a warp writes consecutive
         * features even when the expert list scatters tokens across the batch. */
        wm::store_matrix_sync(&tile.c[wc*NC+j*16][wr*16],acc[j],NR,wm::mem_col_major);
    }
    __syncthreads();
    for (unsigned i = tid; i < NR*NT; i += 256) {
        const unsigned row = r0+i%NR, item = t0+i/NR;
        if (row < M && item < count) {
            const unsigned pair = lists[(uint64_t)e*cap+item];
            out[((uint64_t)(pair/NS)*NO+pair%NS)*M+row] = tile.c[i/NR][i%NR];
        }
    }
#endif
}

/* Keep the packed Q4_K codes in the warp that consumes them. A 16x8
 * instruction computes eight gate rows and the matching up rows, or 16
 * down rows. Only the gathered activations use shared memory. */
template<bool DOWN, unsigned NT>
__global__ __launch_bounds__(256) void matrix_q4_register(float *out, const float *x,
        const char *w0, const char *w1, const int *lists, const int *counts,
        const unsigned *tiles, unsigned NE, unsigned cap) {
#if __CUDA_ARCH__ >= 800
    constexpr unsigned K = DOWN ? 512 : 2048, M = DOWN ? 2048 : 512;
    constexpr unsigned NR = DOWN ? 128 : 64, cols = M/NR;
    const unsigned tid = threadIdx.x, warp = tid/32, lane = tid%32;
    const unsigned job = blockIdx.x/cols;
    if (job >= tiles[NE]) return;
    unsigned e = 0, end = NE;
    while (e < end) {
        const unsigned mid = (e+end)/2;
        if (tiles[mid+1] <= job) e=mid+1; else end=mid;
    }
    const unsigned count = counts[e], t0 = (job-tiles[e])*NT;
    const int *list = lists + (uint64_t)e*cap;
    const unsigned r = blockIdx.x%cols*NR + warp*(NR/8) + lane/4;
    constexpr unsigned rb = (K/256)*sizeof(cuda_block_q4_K);
    const char *rows[2] = {w0 + ((uint64_t)e*M+r)*rb,
        (DOWN ? w0 : w1) + ((uint64_t)e*M+r+(DOWN?8:0))*rb};
    __shared__ __align__(32) __half act[NT][72];
    float acc[NT/8][4] = {};
    uint4 header[2];
    // Each group of four lanes shares one weight row. Together they
    // load 32 bytes and use both nibbles before moving to the next group.
    unsigned codes[2][4], pairs[NT/16];
    float4 vec[NT/16];
    #pragma unroll
    for (unsigned j = 0; j < NT/16; ++j) {
        const unsigned item = t0+j*16+tid/16;
        // Pad with a valid input row. Only real pairs are stored below.
        pairs[j] = item<count ? list[item] : 0;
    }
    auto fetch = [&](unsigned k) {
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const char *p = rows[i] + (k/256)*sizeof(cuda_block_q4_K);
            if (!(k%256)) header[i] = *(const uint4 *)p;
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j)
                codes[i][j] = *(const uint16_t *)(p+16+(k%256/64)*32+j*8+lane%4*2);
        }
        #pragma unroll
        for (unsigned j = 0; j < NT/16; ++j) {
            const unsigned p = DOWN ? pairs[j] : pairs[j]/8;
            vec[j] = *(const float4 *)(x+(uint64_t)p*K+k+tid%16*4);
        }
    };
    fetch(0);
    for (unsigned k = 0; k < K; k += 64) {
        uint4 h[2]={header[0],header[1]};
        unsigned q[2][4];
        memcpy(q,codes,sizeof(q));
        #pragma unroll
        for (unsigned j = 0; j < NT/16; ++j) {
            const float4 v=vec[j];
            __half *p=&act[j*16+tid/16][tid%16*4];
            *(__half2 *)p = __floats2half2_rn(v.x,v.y);
            *(__half2 *)(p+2) = __floats2half2_rn(v.z,v.w);
        }
        __syncthreads();
        if (k+64<K) fetch(k+64);
        #pragma unroll
        for (unsigned side=0;side<2;side++) {
            const unsigned shift = ((k/32+side)%4)*8;
            uint32_t av[2][4];
            #pragma unroll
            for (unsigned i = 0; i < 2; i++) {
                const unsigned low = h[i].y>>shift, high = h[i].z>>shift, packed = h[i].w>>shift;
                const unsigned sc = k%256<128 ? low&63 : (packed&15) | ((low>>6 & 3)<<4);
                const unsigned mn = k%256<128 ? high&63 : (packed>>4&15) | ((high>>6 & 3)<<4);
                const float scale = dev_f16_to_f32(h[i].x) * sc;
                const float offset = dev_f16_to_f32(h[i].x>>16) * mn;
                #pragma unroll
                for (unsigned j=0;j<4;j++) {
                    const unsigned bits = q[i][j]>>(side*4);
                    __half2 v = __floats2half2_rn(scale*(bits&15)-offset,scale*((bits>>8)&15)-offset);
                    memcpy(&av[j/2][(j%2)*2+i], &v, sizeof(v));
                }
            }
            #pragma unroll
            for (unsigned d=0;d<2;d++) {
                #pragma unroll
                for (unsigned j=0;j<NT/8;j++) {
                    uint32_t bv[2];
                    tt_ldmatrix_x2(bv, &act[j*8+lane%8][side*32+d*16+((lane%16)/8)*8]);
                    tt_mma_m16n8k16_f16_f32(acc[j],av[d],bv);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned i=0;i<NT/8;i++) {
        #pragma unroll
        for (unsigned j=0;j<2;j++) {
            const unsigned t=t0+i*8+lane%4*2+j;
            if (t<count) {
                float *o=out+(uint64_t)list[t]*M+r;
                if (DOWN) { o[0]=acc[i][j]; o[8]=acc[i][j+2]; }
                else o[0]=silu(acc[i][j])*acc[i][j+2];
            }
        }
    }
#endif
}


static int matrix_dispatch(float *out, const float *x, const char *w0, const char *w1,
        const int *lists, const int *counts, unsigned type, unsigned NE, unsigned T,
        unsigned NS, unsigned NO, unsigned K, unsigned M, unsigned cap, bool down) {
    const dim3 grid((M + 15) / 16, lists ? NE : 1, std::min(8u, (T + 15) / 16));
    const uint64_t rb = expert_row_bytes(type, K);
    if (ds4_cuda_attn_tokentile_arch_ok() && !getenv("DS4_CUDA_NO_TF32")) {
        if (lists && !g_quality_mode && (type == 16 || type == 10 || type == 12 || type == 39)) {
            /* The 35B routes eight slots over 256 experts. At 1536 tokens
             * and up, 64x64 tiles balance token padding and weight reuse. */
            const bool q4_35b = type == 12 && NE == 256 && NS == 8;
            const unsigned nt = q4_35b ? (T < 1536 ? 32 : 64) :
                                T < 2048 ? 32 : type == 12 ? 96 : 64;
            unsigned *tiles = (unsigned *)cuda_tmp_alloc(((uint64_t)NE+1)*4,"Qwen expert tiles");
            if (!tiles) return 0;
            expert_tiles<<<1,1,0,cuda_decode_stream()>>>(tiles,counts,NE,nt);
            if (!launched()) return 0;
            /* Wider rows reuse activations; Q2_K down is faster at 64 rows. */
            const bool reg = q4_35b && NO == 8 &&
                !(((uintptr_t)x | (uintptr_t)w0 | (uintptr_t)w1) & 15) &&
                (down ? K == 512 && M == 2048 : K == 2048 && M == 512);
            const unsigned nr = reg ? (down ? 128 : 64) :
                nt == 64 && type != 10 && type != 12 ? 128 : 64;
            const uint64_t blocks = (((uint64_t)T*NS+nt-1)/nt+NE)*((M+nr-1)/nr);
            if (blocks > INT_MAX) return 0;
            if (reg) {
#define QWEN_Q4(DOWN, NT) matrix_q4_register<DOWN,NT><<<blocks,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,tiles,NE,cap)
                if (down) {
                    if (nt == 64) QWEN_Q4(true,64);
                    else QWEN_Q4(true,32);
                } else {
                    if (nt == 64) QWEN_Q4(false,64);
                    else QWEN_Q4(false,32);
                }
#undef QWEN_Q4
                return launched();
            }
#define QWEN_HALF(TYPE, DOWN) \
            if (TYPE == 12 && nt == 96) matrix_half_tile<12,DOWN,96><<<blocks,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,tiles,NE,NS,NO,K,M,cap,rb); \
            else if (nt == 64) matrix_half_tile<TYPE,DOWN,64,(TYPE == 10 || TYPE == 12 ? 64 : 128)><<<blocks,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,tiles,NE,NS,NO,K,M,cap,rb); \
            else matrix_half_tile<TYPE,DOWN,32><<<blocks,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,tiles,NE,NS,NO,K,M,cap,rb)
#define QWEN_HALF_TYPE(TYPE) case TYPE: if (down) { QWEN_HALF(TYPE,true); } else { QWEN_HALF(TYPE,false); } break
            switch (type) { QWEN_HALF_TYPE(16); QWEN_HALF_TYPE(10); QWEN_HALF_TYPE(12); QWEN_HALF_TYPE(39); }
#undef QWEN_HALF_TYPE
#undef QWEN_HALF
            return launched();
        }
        unsigned *tiles = NULL;
        dim3 tcgrid((M+63)/64,1,std::min(8u,(T+15)/16));
        if (lists) {
            tiles = (unsigned *)cuda_tmp_alloc(((uint64_t)NE+1)*4,"Qwen expert tile schedule");
            if (!tiles) return 0;
            expert_tiles<<<1,1,0,cuda_decode_stream()>>>(tiles,counts,NE,32);
            if (!launched()) return 0;
            const uint64_t jobs = ((uint64_t)T*NS+31)/32+NE;
            const uint64_t blocks = jobs*((M+31)/32);
            if (blocks > INT_MAX) return 0;
            tcgrid = dim3((unsigned)blocks,1,1);
        }
#define QWEN_TC(TYPE) case TYPE: \
        if (!lists) matrix_tc<TYPE><<<tcgrid,128,0,cuda_decode_stream()>>>(out,x,w0,T,K,M,rb); \
        else if (down) matrix_reg<TYPE,true,2><<<tcgrid,128,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,tiles,NE,NS,NO,K,M,cap,rb); \
        else matrix_reg<TYPE,false,2><<<tcgrid,128,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,tiles,NE,NS,NO,K,M,cap,rb); break
        switch (type) {
        QWEN_TC(0); QWEN_TC(1); QWEN_TC(2); QWEN_TC(8); QWEN_TC(10);
        QWEN_TC(12); QWEN_TC(16); QWEN_TC(30); QWEN_TC(39);
        default: return 0;
        }
#undef QWEN_TC
        return launched();
    }
#define QWEN_MM(TYPE) case TYPE: \
    if (!lists) matrix<TYPE,false,false><<<grid,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,T,NS,NO,K,M,cap,rb); \
    else if (down) matrix<TYPE,true,true><<<grid,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,T,NS,NO,K,M,cap,rb); \
    else matrix<TYPE,false,true><<<grid,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,T,NS,NO,K,M,cap,rb); break
    switch (type) {
    QWEN_MM(0); QWEN_MM(1); QWEN_MM(2); QWEN_MM(8); QWEN_MM(10);
    QWEN_MM(12); QWEN_MM(16); QWEN_MM(30); QWEN_MM(39);
    default: return 0;
    }
#undef QWEN_MM
    return launched();
}

template<unsigned TYPE>
__device__ __forceinline__ float dot(const char *row, const float *x, unsigned n,
        const uint64_t *grid, const uint8_t *signs) {
    float acc = 0;
    if ((TYPE == 1 || TYPE == 30) && !(n%4) && !((uintptr_t)x&15) && !((uintptr_t)row&7)) {
        for (unsigned i = (threadIdx.x&31)*4; i < n; i += 128) {
            const float4 w = value4<TYPE>(row,i,grid,signs), v = *(const float4 *)(x+i);
            acc += w.x*v.x; acc += w.y*v.y; acc += w.z*v.z; acc += w.w*v.w;
        }
    } else {
        for (unsigned i = threadIdx.x & 31; i < n; i += 32) acc += value<TYPE>(row, i, grid, signs) * x[i];
    }
    return sum(acc);
}

template<unsigned TYPE>
__global__ void matvec(float *out, const char *w, const float *x,
                       unsigned K, unsigned M, uint64_t stride) {
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32, tok = blockIdx.y;
    if (row >= M) return;
    const float v = dot<TYPE>(w + row * stride, x + (uint64_t)tok * K, K);
    if (!(threadIdx.x & 31)) out[(uint64_t)tok * M + row] = v;
}

template<unsigned TYPE, unsigned ROWS>
__global__ void matvec_rows(float *out, const char *w, const float *x,
        unsigned T, unsigned K, unsigned M, uint64_t stride) {
    const unsigned row = blockIdx.x*4+threadIdx.x/32, lane = threadIdx.x&31;
    if (row >= M) return;
    float a[ROWS] = {};
    const char *wr = w+(uint64_t)row*stride;
    if ((TYPE == 1 || TYPE == 30) && !(K%4) && !((uintptr_t)x&15) && !((uintptr_t)wr&7)) {
        for (unsigned i = lane*4; i < K; i += 128) {
            const float4 v = value4<TYPE>(wr,i,NULL,NULL);
            #pragma unroll
            for (unsigned t = 0; t < ROWS; t++) if (t < T) {
                const float4 xv = *(const float4 *)(x+(uint64_t)t*K+i);
                a[t] += v.x*xv.x; a[t] += v.y*xv.y; a[t] += v.z*xv.z; a[t] += v.w*xv.w;
            }
        }
    } else {
        for (unsigned i = lane; i < K; i += 32) {
            const float v = value<TYPE>(wr,i);
            #pragma unroll
            for (unsigned t = 0; t < ROWS; t++) if (t < T) a[t] += v*x[(uint64_t)t*K+i];
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < ROWS; t++) if (t < T) {
        const float v = sum(a[t]);
        if (!lane) out[(uint64_t)t*M+row] = v;
    }
}

/* Qwen4-35B projections. Issue several independent BF16 loads together.
 * A two-token verification reads each weight once for both rows. */
template<unsigned K, unsigned T>
__global__ void matvec_bf16(float *out, const char *w, const float *x, unsigned M) {
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= M) return;
    const char *wr = w + (uint64_t)row * K * 2;
    float acc[T] = {};
    #pragma unroll 4
    for (unsigned i = (threadIdx.x & 31) * 4; i < K; i += 128) {
        const float4 b = value4<30>(wr, i, NULL, NULL);
        #pragma unroll
        for (unsigned t = 0; t < T; ++t) {
            const float4 v = *(const float4 *)(x + t * K + i);
            acc[t] += b.x*v.x; acc[t] += b.y*v.y; acc[t] += b.z*v.z; acc[t] += b.w*v.w;
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < T; ++t) {
        const float v = sum(acc[t]);
        if (!(threadIdx.x & 31)) out[(uint64_t)t * M + row] = v;
    }
}

template<unsigned ROWS>
__global__ void matvec_q8(float *out, const char *w, const float *x,
        unsigned T, unsigned K, unsigned M, uint64_t stride) {
    const unsigned row = blockIdx.x*4+threadIdx.x/32, lane = threadIdx.x&31;
    if (row >= M) return;
    const char *wr = w+(uint64_t)row*stride;
    float acc[ROWS] = {};
    auto accumulate = [&](unsigned i) {
        const char *b = wr+(i/32)*34;
        const float scale = __half2float(*(const __half *)b);
        const uint16_t *q = (const uint16_t *)(b+2+i%32);
        const unsigned q01 = q[0], q23 = q[1];
        #pragma unroll
        for (unsigned t = 0; t < ROWS; t++) if (t < T) {
            const float4 v = *(const float4 *)(x+(uint64_t)t*K+i);
            float part = (float)(int8_t)q01*v.x;
            part += (float)(int8_t)(q01>>8)*v.y;
            part += (float)(int8_t)q23*v.z;
            part += (float)(int8_t)(q23>>8)*v.w;
            acc[t] += part*scale;
        }
    };
    if constexpr (ROWS == 1) {
        /* Issue independent weight loads ahead without reordering the sum. */
        #pragma unroll 4
        for (unsigned i = lane*4; i < K; i += 128) accumulate(i);
    } else {
        for (unsigned i = lane*4; i < K; i += 128) accumulate(i);
    }
    #pragma unroll
    for (unsigned t = 0; t < ROWS; t++) if (t < T) {
        const float v = sum(acc[t]);
        if (!lane) out[(uint64_t)t*M+row] = v;
    }
}

static int matvec_dispatch(float *out, const char *w, const float *x,
                           unsigned type, unsigned T, unsigned K, unsigned M) {
    const dim3 grid((M + 3) / 4, T);
    const uint64_t stride = row_bytes(type, K);
    if (!stride) return 0;
    if (type == 30 && T <= 2 && !((uintptr_t)x & 15) && !((uintptr_t)w & 7)) {
#define QWEN_BF16_WIDTH(N) case N: \
        if (T == 1) matvec_bf16<N,1><<<(M+3)/4,128,0,cuda_decode_stream()>>>(out, w, x, M); \
        else matvec_bf16<N,2><<<(M+3)/4,128,0,cuda_decode_stream()>>>(out, w, x, M); \
        return launched()
        switch (K) {
        QWEN_BF16_WIDTH(2048);
        QWEN_BF16_WIDTH(4096);
        QWEN_BF16_WIDTH(8192);
        }
#undef QWEN_BF16_WIDTH
    }
    if (type == 8 && T <= 8 && !((uintptr_t)x&15)) {
#define QWEN_Q8_ROWS(N) matvec_q8<N><<<(M+3)/4,128,0,cuda_decode_stream()>>>(out,w,x,T,K,M,stride)
        if (T == 1) { QWEN_Q8_ROWS(1); }
        else if (T == 2) { QWEN_Q8_ROWS(2); }
        else if (T <= 4) { QWEN_Q8_ROWS(4); }
        else { QWEN_Q8_ROWS(8); }
#undef QWEN_Q8_ROWS
        return launched();
    }
#define QWEN_MV(TYPE) case TYPE: \
    if (T == 2) matvec_rows<TYPE,2><<<(M+3)/4,128,0,cuda_decode_stream()>>>(out,w,x,T,K,M,stride); \
    else if (T > 2 && T <= 4) matvec_rows<TYPE,4><<<(M+3)/4,128,0,cuda_decode_stream()>>>(out,w,x,T,K,M,stride); \
    else if (T > 4 && T <= 8) matvec_rows<TYPE,8><<<(M+3)/4,128,0,cuda_decode_stream()>>>(out,w,x,T,K,M,stride); \
    else matvec<TYPE><<<grid,128,0,cuda_decode_stream()>>>(out,w,x,K,M,stride); break
    switch (type) {
    QWEN_MV(0); QWEN_MV(1); QWEN_MV(2); QWEN_MV(8); QWEN_MV(10);
    QWEN_MV(12); QWEN_MV(16); QWEN_MV(30); QWEN_MV(39);
    default: return 0;
    }
#undef QWEN_MV
    return launched();
}

template<unsigned TYPE>
__global__ void unpack(float *out, const char *w, unsigned K, unsigned M, uint64_t rb) {
    const uint64_t i = (uint64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (i < (uint64_t)K*M) out[i] = value<TYPE>(w+(i/K)*rb,i%K);
}

/* Power-of-two row scaling protects half range. Preserve the residual too,
 * so dense projections retain substantially more than half precision. */
template<unsigned TYPE>
__global__ void pack_half_components(float *scales, __half *hi, __half *lo,
        const char *x, unsigned K, uint64_t rb) {
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    __shared__ float maxima[256], inv;
    float mx = 0;
    for (unsigned k = tid; k < K; k += 256) mx = fmaxf(mx,fabsf(value<TYPE>(x+(uint64_t)row*rb,k)));
    maxima[tid] = mx;
    __syncthreads();
    for (unsigned d = 128; d; d /= 2) {
        if (tid < d) maxima[tid] = fmaxf(maxima[tid],maxima[tid+d]);
        __syncthreads();
    }
    if (!tid) {
        const int e = maxima[0] > 0 ? max(-120,min(120,(int)((__float_as_uint(maxima[0])>>23)&255)-127)) : 0;
        inv = ldexpf(1,-e); scales[row] = ldexpf(1,e);
    }
    __syncthreads();
    for (unsigned k = tid; k < K; k += 256) {
        const float v = value<TYPE>(x+(uint64_t)row*rb,k)*inv;
        const __half h = __float2half_rn(v);
        hi[(uint64_t)row*K+k] = h;
        lo[(uint64_t)row*K+k] = __float2half_rn((v-__half2float(h))*4096);
    }
}

__global__ void dense_rescale(float *out, const float *scales,
        unsigned M, unsigned N) {
    const uint64_t i = (uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if (i < (uint64_t)M*N) out[i] *= scales[i/M];
}

/* Short projections reuse the weights for both activation components.
 * Keep separate FP32 sums and the same scaled residual as the cuBLAS path. */
__global__ void dense_f16_components(float *out, const __half *xh, const __half *xl,
        const __half *w, const float *scales, unsigned T, unsigned K, unsigned M) {
#if __CUDA_ARCH__ >= 800
    namespace wm = nvcuda::wmma;
    const unsigned tid = threadIdx.x, warp = tid/32;
    const unsigned m0 = blockIdx.x*64, t0 = blockIdx.y*64;
    union Tile { __half data[3][64][72]; float result[64][64]; };
    __shared__ __align__(32) Tile tile;
    wm::fragment<wm::accumulator,16,16,16,float> hi[2], lo[2];
    for (unsigned j = 0; j < 2; j++) {
        wm::fill_fragment(hi[j],0);
        wm::fill_fragment(lo[j],0);
    }
    for (unsigned k0 = 0; k0 < K; k0 += 64) {
        for (unsigned i = tid*8; i < 4096; i += 2048) {
            const unsigned r = i/64, k = i%64;
            const bool valid_w = m0+r < M, valid_x = t0+r < T;
            tt_cp_async_16B(&tile.data[0][r][k],w+((uint64_t)(valid_w ? m0+r : 0))*K+k0+k,valid_w);
            tt_cp_async_16B(&tile.data[1][r][k],xh+((uint64_t)(valid_x ? t0+r : 0))*K+k0+k,valid_x);
            tt_cp_async_16B(&tile.data[2][r][k],xl+((uint64_t)(valid_x ? t0+r : 0))*K+k0+k,valid_x);
        }
        tt_cp_async_commit();
        tt_cp_async_wait_group<0>();
        __syncthreads();
        for (unsigned k = 0; k < 64; k += 16) {
            wm::fragment<wm::matrix_a,16,16,16,__half,wm::row_major> a;
            wm::load_matrix_sync(a,&tile.data[0][(warp%4)*16][k],72);
            for (unsigned j = 0; j < 2; j++) {
                wm::fragment<wm::matrix_b,16,16,16,__half,wm::col_major> b, c;
                wm::load_matrix_sync(b,&tile.data[1][(warp/4)*32+j*16][k],72);
                wm::load_matrix_sync(c,&tile.data[2][(warp/4)*32+j*16][k],72);
                wm::mma_sync(hi[j],a,b,hi[j]);
                wm::mma_sync(lo[j],a,c,lo[j]);
            }
        }
        __syncthreads();
    }
    for (unsigned j = 0; j < 2; j++) {
        for (unsigned i = 0; i < hi[j].num_elements; i++) hi[j].x[i] += lo[j].x[i]*0x1p-12f;
        wm::store_matrix_sync(&tile.result[(warp%4)*16][(warp/4)*32+j*16],hi[j],64,wm::mem_row_major);
    }
    __syncthreads();
    for (unsigned i = tid; i < 4096; i += 256) {
        const unsigned m = m0+i%64, t = t0+i/64;
        if (m < M && t < T) out[(uint64_t)t*M+m] = tile.result[i%64][i/64]*scales[t];
    }
#endif
}

/* Use the original BF16 weight matrix and split FP32 activations into two BF16 operands. Accumulate
 * the residual product first so it is only rounded once into the final sum. */
__global__ void split_bf16_activation(uint16_t *hi, uint16_t *lo, const float *x, uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t bits = __float_as_uint(x[i]);
    // Truncation keeps the leading operand finite for every finite input.
    hi[i] = (uint16_t)(bits >> 16);
    const uint32_t tail = __float_as_uint(x[i] - __uint_as_float(bits & 0xffff0000u));
    lo[i] = (uint16_t)((tail + 0x7fffu + ((tail >> 16) & 1u)) >> 16);
}

static int dense_bf16_blas(float *out, const float *x, const char *w,
                           unsigned T, unsigned K, unsigned M) {
    const uint64_t n = (uint64_t)T * K;
    uint16_t *hi = (uint16_t *)cuda_tmp_alloc(n * 2 * sizeof(*hi), "Qwen BF16 activation pair");
    if (!hi) return 0;
    uint16_t *lo = hi + n;
    split_bf16_activation<<<(n + 255) / 256, 256, 0, cuda_decode_stream()>>>(hi, lo, x, n);
    if (!launched()) return 0;
    const float one = 1.0f, zero = 0.0f;
    return cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0), CUBLAS_OP_T, CUBLAS_OP_N, M, T, K,
                &one, w, CUDA_R_16BF, K, lo, CUDA_R_16BF, K, &zero, out, CUDA_R_32F, M,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "Qwen BF16 residual projection") &&
           cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0), CUBLAS_OP_T, CUBLAS_OP_N, M, T, K,
                &one, w, CUDA_R_16BF, K, hi, CUDA_R_16BF, K, &one, out, CUDA_R_32F, M,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "Qwen BF16 leading projection");
}

static int dense_f16_blas(float *out, const float *x, const __half *w,
        unsigned T, unsigned K, unsigned M) {
    const uint64_t xn = (uint64_t)T*K;
    __half *hi = (__half *)cuda_tmp_alloc((xn+T)*4, "Qwen F16 projection scratch");
    if (!hi) return 0;
    __half *lo = hi+xn;
    float *scales = (float *)(lo+xn);
    pack_half_components<0><<<T,256,0,cuda_decode_stream()>>>(scales,hi,lo,(const char *)x,K,(uint64_t)K*4);
    if (!launched()) return 0;
    if (K <= 512 && K%64 == 0 && T >= 32 && ds4_cuda_attn_tokentile_arch_ok()) {
        dense_f16_components<<<dim3((M+63)/64,(T+63)/64),256,0,cuda_decode_stream()>>>(out,hi,lo,w,scales,T,K,M);
        return launched();
    }
    const float zero = 0, one = 1, low = 0x1p-12f;
    if (!cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0),CUBLAS_OP_T,CUBLAS_OP_N,
                M,T,K,&low,w,CUDA_R_16F,K,lo,CUDA_R_16F,K,&zero,out,CUDA_R_32F,M,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT), "Qwen F16 residual projection") ||
        !cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0),CUBLAS_OP_T,CUBLAS_OP_N,
                M,T,K,&one,w,CUDA_R_16F,K,hi,CUDA_R_16F,K,&one,out,CUDA_R_32F,M,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT), "Qwen F16 leading projection")) return 0;
    dense_rescale<<<((uint64_t)M*T+255)/256,256,0,cuda_decode_stream()>>>(out,scales,M,T);
    return launched();
}

__global__ void dense_rescale2(float *out, const float *xs, const float *ws,
        unsigned M, unsigned T, unsigned stride) {
    const uint64_t i = (uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if (i < (uint64_t)M*T) {
        const uint64_t dst = (i/M)*stride+i%M;
        out[dst] = out[dst]*xs[i/M]*ws[i%M];
    }
}

static int dense_q8_blas(float *out, const float *x, const char *w,
        unsigned T, unsigned K, unsigned M) {
    const unsigned bound = (unsigned)std::max(UINT64_C(1),(UINT64_C(32)<<20)/((uint64_t)K*4));
    const unsigned tile = std::min(M,bound >= 64 ? bound/64*64 : bound);
    const uint64_t xn = (uint64_t)T*K, wn = (uint64_t)tile*K;
    __half *xh = (__half *)cuda_tmp_alloc((xn+wn+T+tile)*4,"Qwen Q8 projection scratch");
    if (!xh) return 0;
    __half *xl = xh+xn, *wh = xl+xn, *wl = wh+wn;
    float *xs = (float *)(wl+wn), *ws = xs+T;
    pack_half_components<0><<<T,256,0,cuda_decode_stream()>>>(xs,xh,xl,(const char *)x,K,(uint64_t)K*4);
    if (!launched()) return 0;
    const float zero = 0, one = 1, low = 0x1p-12f;
    const uint64_t rb = row_bytes(8,K);
    for (unsigned r = 0; r < M; r += tile) {
        const unsigned n = std::min(tile,M-r);
        pack_half_components<8><<<n,256,0,cuda_decode_stream()>>>(ws,wh,wl,w+(uint64_t)r*rb,K,rb);
        if (!launched()) return 0;
        if (!cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0),CUBLAS_OP_T,CUBLAS_OP_N,
                n,T,K,&low,wl,CUDA_R_16F,K,xh,CUDA_R_16F,K,&zero,out+r,CUDA_R_32F,M,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),"Qwen Q8 weight residual") ||
            !cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0),CUBLAS_OP_T,CUBLAS_OP_N,
                n,T,K,&low,wh,CUDA_R_16F,K,xl,CUDA_R_16F,K,&one,out+r,CUDA_R_32F,M,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),"Qwen Q8 input residual") ||
            !cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0),CUBLAS_OP_T,CUBLAS_OP_N,
                n,T,K,&one,wh,CUDA_R_16F,K,xh,CUDA_R_16F,K,&one,out+r,CUDA_R_32F,M,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),"Qwen Q8 leading product")) return 0;
        dense_rescale2<<<((uint64_t)n*T+255)/256,256,0,cuda_decode_stream()>>>(out+r,xs,ws,n,T,M);
        if (!launched()) return 0;
    }
    return 1;
}

/* Bound the temporary weight expansion instead of retaining an FP32 copy
 * of each projection. cuBLAS uses FP32 math, including FP32 activations. */
static int dense_blas(float *out, const float *x, const char *w,
        unsigned type, unsigned T, unsigned K, unsigned M) {
    const unsigned tile = std::min(M, (unsigned)std::max(UINT64_C(1), (UINT64_C(64)*1024*1024)/((uint64_t)K*4)));
    float *scratch = type ? (float *)cuda_tmp_alloc((uint64_t)tile*K*4, "Qwen dense FP32 tile") : NULL;
    if (type && !scratch) return 0;
    const uint64_t rb = row_bytes(type,K);
    const float alpha = 1, beta = 0;
    for (unsigned r = 0; r < M; r += tile) {
        const unsigned n = std::min(tile,M-r);
        const float *wf = type ? scratch : (const float *)w+(uint64_t)r*K;
        if (type) {
#define QWEN_UNPACK(TYPE) case TYPE: unpack<TYPE><<<((uint64_t)n*K+255)/256,256,0,cuda_decode_stream()>>>(scratch,w+(uint64_t)r*rb,K,n,rb); break
            switch (type) {
            QWEN_UNPACK(1); QWEN_UNPACK(2); QWEN_UNPACK(8); QWEN_UNPACK(10);
            QWEN_UNPACK(12); QWEN_UNPACK(16); QWEN_UNPACK(30); QWEN_UNPACK(39);
            default: return 0;
            }
#undef QWEN_UNPACK
            if (!launched()) return 0;
        }
        if (!cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0),CUBLAS_OP_T,CUBLAS_OP_N,
                n,T,K,&alpha,wf,CUDA_R_32F,K,x,CUDA_R_32F,K,&beta,out+r,CUDA_R_32F,M,
                CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT), "Qwen FP32 projection")) return 0;
    }
    return 1;
}

__global__ void mtp_stage(float *cat, const float *e, const float *R,
        const float *ge, const float *gh, unsigned E, unsigned hc, float eps) {
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    const bool emb = row == 0;
    const unsigned n = emb ? E : E * hc;
    const float *rs = emb ? e : R;
    __shared__ float red[32];
    float ss = 0;
    for (unsigned i = tid; i < n; i += blockDim.x) ss += rs[i] * rs[i];
    const float inv = rsqrtf(block_sum(ss, red) / n + eps);
    const float *src = emb ? e : R + (uint64_t)(row - 1) * E;
    const float *g = emb ? ge : gh + (uint64_t)(row - 1) * E;
    float *o = cat + (uint64_t)row * 2 * E;
    for (unsigned i = tid; i < E; i += blockDim.x) {
        o[(emb ? 0 : E) + i] = src[i] * inv * g[i];
        o[(emb ? E : 0) + i] = 0;
    }
}

__global__ void mtp_combine(float *out, const float *proj, unsigned E, unsigned hc) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < E * hc) out[i] = proj[i % E] + proj[E + i];
}

struct max_pair { float value; int index; };
template<bool FINISH>
__global__ void argmax(int *out, max_pair *scratch, const float *logits, unsigned n) {
    const unsigned tid = threadIdx.x;
    __shared__ max_pair best[256];
    max_pair v = {-1e30f, 0};
    for (unsigned i = (FINISH ? 0 : blockIdx.x * 4096) + tid;
         i < (FINISH ? n : min(n, (blockIdx.x + 1) * 4096)); i += 256) {
        const max_pair p = FINISH ? scratch[i] : max_pair{logits[i], (int)i};
        if (p.value > v.value || (p.value == v.value && p.index < v.index)) v = p;
    }
    best[tid] = v;
    __syncthreads();
    for (unsigned s = 128; s; s /= 2) {
        if (tid < s) {
            const max_pair p = best[tid + s], q = best[tid];
            if (p.value > q.value || (p.value == q.value && p.index < q.index)) best[tid] = p;
        }
        __syncthreads();
    }
    if (!tid) { if (FINISH) *out = best[0].index; else scratch[blockIdx.x] = best[0]; }
}

__global__ void vis_patch(float *x, const float *a, const float *b, const float *bias,
        const float *pos, unsigned N, unsigned E) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (uint64_t)N * E) x[i] = a[i] + b[i] + bias[i % E] + pos[i];
}

__global__ void vis_norm(float *out, const float *x, const float *w, const float *b, unsigned E, float eps) {
    const unsigned tid = threadIdx.x;
    const uint64_t base = (uint64_t)blockIdx.x * E;
    __shared__ float red[32];
    float v = 0;
    for (unsigned i = tid; i < E; i += blockDim.x) v += x[base + i];
    const float mean = block_sum(v, red) / E;
    v = 0;
    for (unsigned i = tid; i < E; i += blockDim.x) { const float d = x[base + i] - mean; v += d*d; }
    const float inv = rsqrtf(block_sum(v, red) / E + eps);
    for (unsigned i = tid; i < E; i += blockDim.x) out[base + i] = (x[base + i] - mean) * inv * w[i] + b[i];
}

__global__ void vis_qkv(float *q, float *k, float *v, const float *qkv, const float *bias,
        unsigned H, unsigned D, unsigned grid_w) {
    const unsigned row = blockIdx.x, tid = threadIdx.x, E = H*D, hd = D/2, qd = D/4;
    const unsigned blk = row/4, within = row%4, w2 = grid_w/2;
    const float hp = (blk/w2)*2 + within/2, wp = (blk%w2)*2 + within%2;
    const float *src = qkv + (uint64_t)row*3*E;
    const uint64_t off = (uint64_t)row*E;
    for (unsigned idx = tid; idx < 2*H*hd; idx += blockDim.x) {
        const unsigned part = idx/(H*hd), rem = idx%(H*hd), h = rem/hd, i = rem%hd;
        const unsigned base = part*E + h*D;
        const float x0 = src[base+i] + bias[base+i], x1 = src[base+i+hd] + bias[base+i+hd];
        const unsigned j = i < qd ? i : i-qd;
        const float theta = (i < qd ? hp : wp) * powf(10000.0f, -2.0f*j/hd);
        float s, c; sincosf(theta, &s, &c);
        float *dst = part ? k : q;
        dst[off+h*D+i] = x0*c - x1*s;
        dst[off+h*D+i+hd] = x0*s + x1*c;
    }
    for (unsigned i = tid; i < E; i += blockDim.x) v[off+i] = src[2*E+i] + bias[2*E+i];
}

__global__ void vis_attention(float *out, const float *q, const float *k, const float *v,
        unsigned N, unsigned H, unsigned D) {
    const unsigned row = blockIdx.x, h = blockIdx.y, lane = threadIdx.x, E = H*D;
    const uint64_t qb = (uint64_t)row*E + h*D;
    float query[3] = {}, acc[3] = {};
    for (unsigned j = 0; j < 3; j++) if (lane+j*32 < D) query[j] = q[qb+lane+j*32];
    float mx = -INFINITY, denom = 0;
    for (unsigned p = 0; p < N; p++) {
        const uint64_t kb = (uint64_t)p*E + h*D;
        float score = 0;
        for (unsigned j = 0; j < 3; j++) if (lane+j*32 < D) score += query[j]*k[kb+lane+j*32];
        score = sum(score) * rsqrtf((float)D);
        const float nm = fmaxf(mx, score), old = expf(mx-nm), prob = expf(score-nm);
        denom = denom*old + prob;
        for (unsigned j = 0; j < 3; j++) if (lane+j*32 < D) acc[j] = acc[j]*old + prob*v[kb+lane+j*32];
        mx = nm;
    }
    for (unsigned j = 0; j < 3; j++) if (lane+j*32 < D) out[qb+lane+j*32] = acc[j]/denom;
}

__global__ void vis_add(float *x, const float *add, const float *bias, unsigned N, unsigned E, unsigned mode) {
    const uint64_t i = (uint64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= (uint64_t)N*E) return;
    if (add) { x[i] += add[i] + bias[i%E]; return; }
    float t = x[i] + bias[i%E];
    if (!mode) t *= .5f * (1 + tanhf(fminf(30, fmaxf(-30, .7978845608f*(t+.044715f*t*t*t)))));
    else if (mode == 1) t *= .5f * (1 + erff(t*.70710678f));
    x[i] = t;
}

__global__ void hc_norm(float *xn, float *inj, const float *R, const float *gamma,
                        const char *wi, unsigned type, unsigned E, unsigned hc,
                        unsigned ni, float eps) {
    const unsigned stream = blockIdx.x / 8, chunk = blockIdx.x % 8, tok = blockIdx.y;
    const unsigned tid = threadIdx.x, dim = E * hc;
    const uint64_t base = ((uint64_t)tok * hc + stream) * E;
    __shared__ float red[32];
    float ss = 0;
    for (unsigned i = tid; i < E; i += blockDim.x) ss += R[base + i] * R[base + i];
    const float inv = rsqrtf(block_sum(ss, red) / E + eps);
    float acc[4] = {};
    const unsigned per = (E + 7) / 8, end = min(E, (chunk + 1) * per);
    for (unsigned i = chunk * per + tid; i < end; i += blockDim.x) {
        const float v = R[base + i] * inv * gamma[stream * E + i];
        xn[base + i] = v;
        for (unsigned j = 0; j < ni; j++) acc[j] += scalar(wi, j * dim + stream * E + i, type) * v;
    }
    for (unsigned j = 0; j < ni; j++) {
        const float v = block_sum(acc[j], red);
        if (!tid) inj[((uint64_t)tok * hc * 8 + stream * 8 + chunk) * ni + j] = v;
    }
}

/* Prefill has enough tokens to share one normalization across all eight
 * injection chunks. Each warp preserves the four partial sums of the
 * decode kernel, including their order, without rereading R eight times. */
template<unsigned TYPE>
__global__ void hc_norm_prefill(float *xn, float *inj, const float *R,
        const float *gamma, const char *wi, unsigned E, unsigned hc,
        unsigned ni, float eps) {
    const unsigned stream = blockIdx.x, tok = blockIdx.y;
    const unsigned tid = threadIdx.x, lane = tid & 31, chunk = tid / 32;
    const unsigned dim = E * hc, per = (E + 7) / 8;
    const uint64_t base = ((uint64_t)tok * hc + stream) * E;
    __shared__ float red[32];
    float ss = 0;
    if (tid < 128) for (unsigned i = tid; i < E; i += 128)
        ss += R[base+i] * R[base+i];
    const float inv = rsqrtf(block_sum(ss,red) / E + eps);
    float acc[4][4] = {};
    const unsigned end = min(E,(chunk+1)*per);
    #pragma unroll
    for (unsigned part = 0; part < 4; part++) {
        for (unsigned i = chunk*per+lane+part*32; i < end; i += 128) {
            const float v = R[base+i] * inv * gamma[stream*E+i];
            xn[base+i] = v;
            #pragma unroll
            for (unsigned j = 0; j < 4; j++) if (j < ni)
                acc[j][part] += value<TYPE>(wi,j*dim+stream*E+i) * v;
        }
    }
    #pragma unroll
    for (unsigned j = 0; j < 4; j++) if (j < ni) {
        float v = 0;
        #pragma unroll
        for (unsigned part = 0; part < 4; part++) v += sum(acc[j][part]);
        if (!lane) inj[((uint64_t)tok*hc*8+stream*8+chunk)*ni+j] = v;
    }
}

template<unsigned TYPE>
__global__ void hc_mix(float *out, const float *xn, const float *lo,
                       const char *up, unsigned E, unsigned hc, unsigned rank, uint64_t rb) {
    const unsigned d = blockIdx.x * 4 + threadIdx.x / 32, tok = blockIdx.y;
    __shared__ __align__(16) float activated[512];
    if (rank <= 512) {
        for (unsigned r = threadIdx.x; r < rank; r += blockDim.x)
            activated[r] = silu(lo[(uint64_t)tok*rank+r]/hc);
        __syncthreads();
    }
    if (d >= E) return;
    const unsigned lane = threadIdx.x & 31, stream = lane / 8, l = lane % 8;
    float a = 0;
    if (stream < hc) {
        const char *row = up+((uint64_t)stream*E+d)*rb;
        if (!(rank%4) && rank <= 512 &&
            !(TYPE == 0 ? (uintptr_t)row&15 : TYPE == 1 ? (uintptr_t)row&7 : 0)) {
            for (unsigned r = l*4; r < rank; r += 32) {
                const float4 w = value4<TYPE>(row,r,NULL,NULL), v = *(const float4 *)(activated+r);
                a += w.x*v.x; a += w.y*v.y; a += w.z*v.z; a += w.w*v.w;
            }
        } else {
            for (unsigned r = l; r < rank; r += 8)
                a += value<TYPE>(row,r) *
                    (rank <= 512 ? activated[r] : silu(lo[(uint64_t)tok * rank + r] / hc));
        }
    }
    for (unsigned off = 1; off <= 4; off *= 2) a += __shfl_xor_sync(0xffffffff, a, off);
    float v = stream < hc ? sigmoid(a) * xn[((uint64_t)tok * hc + stream) * E + d] : 0;
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 16);
    if (!lane) out[(uint64_t)tok * E + d] = v / hc;
}

__device__ float injection(const float *inj, unsigned hc, unsigned stream) {
    float v = 0;
    for (unsigned i = 0; i < hc * 8; i++) v += inj[i * hc + stream];
    return 2 * sigmoid(v / hc);
}

__global__ void hc_combine(float *R, const float *out, const float *inj, unsigned E, unsigned hc) {
    const unsigned d = blockIdx.x * blockDim.x + threadIdx.x, tok = blockIdx.y;
    __shared__ float weights[4];
    if (threadIdx.x < hc) weights[threadIdx.x] = injection(inj + (uint64_t)tok * hc * hc * 8, hc, threadIdx.x);
    __syncthreads();
    if (d >= E) return;
    for (unsigned s = 0; s < hc; s++) R[((uint64_t)tok * hc + s) * E + d] += weights[s] * out[(uint64_t)tok * E + d];
}

/* N values a lane, 32/N lanes a scale: value `i` of a row and the next ones, the same bits as `quantize` of the records. */
template<unsigned N>
__device__ __forceinline__ void quantized(const float *v, uint64_t i, int8_t *q, float2 *s) {
    float m = 0;
    #pragma unroll
    for (unsigned k = 0; k < N; k++) m = fmaxf(m, fabsf(v[k]));
    #pragma unroll
    for (unsigned o = 16 / N; o; o /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    const float d = m * (1.0f / 127.0f), r = m > 0.0f ? 127.0f / m : 0.0f;
    int t = 0;
    #pragma unroll
    for (unsigned k = 0; k < N; k++) { const int a = __float2int_rn(v[k] * r); q[i + k] = (int8_t)a; t += a; }
    #pragma unroll
    for (unsigned o = 16 / N; o; o /= 2) t += __shfl_xor_sync(0xffffffff, t, o);
    if (!(i & 31)) s[i / 32] = make_float2(d, d * (float)t);
}
/* Decode, 4 streams of 2048: what the last block or the experts gave goes into R, then the next norm and its injections.
 * A block has a stream of a token, four warps an injection chunk; the work of a token does not depend on their number.
 * blk, else part (9 slots) with weights and sg, else nothing to add; old: injections written by the former step.
 * q8, qs: xn in int8 too for the next product, when not NULL. */
template<unsigned TYPE>
__global__ void hc_step(float *xn, float *inj, float *R, const float *old, const float *blk, const float *part,
        const float *weights, const float *sg, const float *gamma, const char *wi, float eps, int8_t *q8, float2 *qs) {
    const unsigned E = 2048, stream = blockIdx.x, tok = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const uint64_t base = ((uint64_t)tok * 4 + stream) * E;
    __shared__ float red[33], w[9], quarter[4][32];
    float v[2], a[2] = {}, g[2], q[2][4], ss = 0;
    #pragma unroll
    for (unsigned p = 0; p < 2; p++) {                       /* every read before the first wait */
        const unsigned i = warp * 64 + lane + p * 32;
        v[p] = R[base + i];
        g[p] = gamma[stream * E + i];
        if (old && blk) a[p] = blk[(uint64_t)tok * E + i];
        if (wi)
            #pragma unroll
            for (unsigned j = 0; j < 4; j++) q[p][j] = value<TYPE>(wi, (j * 4 + stream) * E + i);
    }
    if (old) {
        if (warp == 0) {
            const float x = sum(old[(uint64_t)tok * 128 + lane * 4 + stream]);
            if (!lane) red[32] = 2 * sigmoid(x / 4);
        }
        if (!blk && threadIdx.x < 9) w[threadIdx.x] = threadIdx.x < 8 ? weights[(uint64_t)tok * 8 + threadIdx.x] : sigmoid(sg[tok]);
        __syncthreads();
    }
    const float share = old ? red[32] : 0;
    #pragma unroll
    for (unsigned p = 0; p < 2; p++) {
        const unsigned i = warp * 64 + lane + p * 32;
        if (old) {
            if (!blk)
                #pragma unroll
                for (unsigned s = 0; s < 9; s++) a[p] += w[s] * part[((uint64_t)tok * 9 + s) * E + i];
            v[p] += share * a[p];
            R[base + i] = v[p];
        }
        ss += v[p] * v[p];
    }
    ss = sum(ss);
    if (!lane) red[warp] = ss;
    __syncthreads();
    ss = 0;
    #pragma unroll
    for (unsigned c = 0; c < 32; c++) ss += red[c];
    const float inv = rsqrtf(ss / E + eps);
    float acc[4] = {};
    #pragma unroll
    for (unsigned p = 0; p < 2; p++) {
        const unsigned i = warp * 64 + lane + p * 32;
        const float x = v[p] * inv * g[p];
        xn[base + i] = x;
        if (q8) quantized<1>(&x, base + i, q8, qs);
        if (wi)
            #pragma unroll
            for (unsigned j = 0; j < 4; j++) acc[j] += q[p][j] * x;
    }
    if (wi) {
        #pragma unroll
        for (unsigned j = 0; j < 4; j++) {
            const float x = sum(acc[j]);
            if (!lane) quarter[j][warp] = x;
        }
        __syncthreads();
        if (threadIdx.x < 32) {                              /* 8 chunks, 4 rows */
            const unsigned c = threadIdx.x & 7, j = threadIdx.x >> 3;
            const float *const f = &quarter[j][c * 4];
            inj[((uint64_t)tok * 32 + stream * 8 + c) * 4 + j] = f[0] + f[1] + f[2] + f[3];
        }
    }
}

__device__ void route_top(unsigned t, int *selected, float *weights, const float *logits, const float *x, const float *gate, float *shared_gate);
/* The router of 256 experts in F32: 4 rows a block, two warps a row.  The last block of a token to end makes the choices.
 * count: a counter a token, left at 0. */
__global__ void route(float *out, const float *w, const float *x, int *count, int *selected, float *weights, const float *gate, float *shared_gate) {
    __shared__ int before;
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 64, half = (threadIdx.x / 32) & 1, lane = threadIdx.x & 31, t = blockIdx.y;
    const float4 *const a = (const float4 *)(w + (uint64_t)row * 2048) + half * 32 + lane, *const b = (const float4 *)(x + (uint64_t)t * 2048) + half * 32 + lane;
    __shared__ float red[8];
    float v = 0;
    #pragma unroll
    for (unsigned i = 0; i < 512; i += 64) { const float4 p = a[i], q = b[i]; v += p.x * q.x; v += p.y * q.y; v += p.z * q.z; v += p.w * q.w; }
    v = sum(v);
    if (!lane) red[threadIdx.x / 32] = v;
    __syncthreads();
    if (!(threadIdx.x & 63)) out[(uint64_t)t * 256 + row] = red[threadIdx.x / 32] + red[threadIdx.x / 32 + 1];
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) { before = atomicAdd(count + t, 1); __threadfence(); }
    __syncthreads();
    if (before != 63) return;
    if (!threadIdx.x) count[t] = 0;
    __threadfence();
    route_top(t, selected, weights, out, x, gate, shared_gate);
}
/* `router` for 256 experts and 8 choices: the same values in the same order.  Each warp has a value at least as large as the
 * least of the 8 warps' maxima, so 8 values go before any smaller one: only the others are compared with one another. */
__device__ __forceinline__ void route_top(unsigned t, int *selected, float *weights, const float *logits, const float *x, const float *gate, float *shared_gate) {
    const unsigned tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    __shared__ float red[32], best[8];
    __shared__ __align__(16) float all[256];
    __shared__ unsigned who[8];
    __shared__ unsigned char id[256];
    const float l = *(const volatile float *)(logits + (uint64_t)t * 256 + tid);
    float mx = l;
    #pragma unroll
    for (unsigned o = 16; o; o /= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    if (!lane) best[warp] = mx;
    __syncthreads();
    float least = mx;
    #pragma unroll
    for (unsigned i = 0; i < 8; i++) { mx = fmaxf(mx, best[i]); least = fminf(least, best[i]); }
    float p = expf(l - mx);
    const float total = block_sum(p, red);
    p /= total;
    const float bar = 0.99999f * (expf(least - mx) / total);   /* the share of that value, or a little less */
    float v = 0;
    #pragma unroll
    for (unsigned i = 0; i < 2048; i += 256) v += gate[i + tid] * x[(uint64_t)t * 2048 + i + tid];
    v = block_sum(v, red);
    if (!tid) shared_gate[t] = v;
    __syncthreads();
    /* side by side, in the order of their numbers, up to a multiple of 4 */
    const bool in = !(p < bar);
    const unsigned votes = __ballot_sync(0xffffffff, in);
    if (!lane) who[warp] = __popc(votes);
    __syncthreads();
    unsigned at = __popc(votes & ((1u << lane) - 1u)), n = 0;
    #pragma unroll
    for (unsigned i = 0; i < 8; i++) { if (i < warp) at += who[i]; n += who[i]; }
    __syncthreads();
    if (in) { all[at] = p; id[at] = (unsigned char)tid; }
    if (tid >= n && tid < ((n + 3u) & ~3u)) all[tid] = -1.0f;
    if (tid < 8) { best[tid] = 0; who[tid] = tid; }
    __syncthreads();
    /* the rank of a value: how many go before it, the smaller number first among equals */
    if (in) {
        unsigned rank = 0;
        for (unsigned i = 0; i < n; i += 4) {
            const float4 o = *(const float4 *)(all + i);
            rank += (o.x > p || (o.x == p && i < at)) + (o.y > p || (o.y == p && i + 1 < at))
                  + (o.z > p || (o.z == p && i + 2 < at)) + (o.w > p || (o.w == p && i + 3 < at));
        }
        if (rank < 8) { best[rank] = p; who[rank] = id[at]; }
    }
    __syncthreads();
    if (tid < 8) {
        float denom = 0;
        for (unsigned s = 0; s < 8; s++) denom += best[s];
        selected[(uint64_t)t * 8 + tid] = (int)who[tid]; weights[(uint64_t)t * 8 + tid] = best[tid] / denom;
    }
}

__global__ void hc_lo(float *dst, const float *src, uint64_t n, unsigned hc) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = silu(src[i] / hc);
}

/* The same from 4 sums, each over the columns of a stream (m5iq_parts). */
__global__ void hc_lo_four(float *dst, const float *src, uint64_t n, unsigned hc) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = silu((src[i] + src[n + i] + src[2 * n + i] + src[3 * n + i]) / hc);
}
__global__ void hc_rows(float *dst, const float *up, const float *xn, unsigned E, unsigned hc) {
    const unsigned d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= E) return;
    float v = 0;
    for (unsigned s = 0; s < hc; s++) {
        const uint64_t i = ((uint64_t)t * hc + s) * E + d;
        v += sigmoid(up[i]) * xn[i];
    }
    dst[(uint64_t)t * E + d] = v / hc;
}

/* Prompts, 4 streams of 2048, the two products in packed form: hc_norm_prefill, but what the next product reads goes out in int8,
 * by 8 columns as m5iq::quantize_tiled lays it, and not in floats; hc_rows_from finds the normalized rows again in R, with the
 * factor of each stream: 12 MB in and 3 out for 384 tokens instead of 25 in and 28 out. */
template<unsigned TYPE>
__global__ void hc_norm_tiled(int8_t *q, float2 *qs, float *factor, float *inj, const float *R, const float *gamma, const char *wi, float eps) {
    enum { E = 2048, HC = 4, DIM = E * HC };
    const unsigned stream = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, lane = tid & 31, chunk = tid / 32;
    const float *const row = R + (uint64_t)tok * DIM + stream * E;
    __shared__ float red[32];
    float ss = 0;
    if (tid < 128) for (unsigned i = tid; i < E; i += 128) ss += row[i] * row[i];
    const float inv = rsqrtf(block_sum(ss,red) / E + eps);
    if (!tid) factor[(uint64_t)tok * HC + stream] = inv;
    const uint64_t eight = (uint64_t)(tok >> 3) * 2 * DIM;    /* words before these 8 columns */
    float acc[4][4] = {};
    #pragma unroll
    for (unsigned part = 0; part < 4; part++) {
        for (unsigned i = chunk * 256 + lane + part * 32; i < (chunk + 1) * 256; i += 128) {
            const float v = row[i] * inv * gamma[stream * E + i];
            float m = fabsf(v);
            #pragma unroll
            for (unsigned o = 16; o; o /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
            const float d = m * (1.0f / 127.0f), r = m > 0.0f ? 127.0f / m : 0.0f;
            const int a = __float2int_rn(v * r);
            const unsigned at = stream * E + i, w = at / 4;
            ((int8_t *)((uint32_t *)q + eight + (w >> 4) * 128 + ((tok & 7) * 4 + (w & 3)) * 4 + ((w >> 2) & 3)))[at & 3] = (int8_t)a;
            int t = a;
            #pragma unroll
            for (unsigned o = 16; o; o /= 2) t += __shfl_xor_sync(0xffffffff, t, o);
            if (!lane) qs[(uint64_t)(tok >> 3) * (DIM / 4) + at / 32 * 8 + (tok & 7)] = make_float2(d, d * (float)t);
            if (inj)
                #pragma unroll
                for (unsigned j = 0; j < HC; j++) acc[j][part] += value<TYPE>(wi, j * DIM + at) * v;
        }
    }
    if (inj)
        #pragma unroll
        for (unsigned j = 0; j < HC; j++) {
            float v = 0;
            #pragma unroll
            for (unsigned part = 0; part < 4; part++) v += sum(acc[j][part]);
            if (!lane) inj[((uint64_t)tok * HC * 8 + stream * 8 + chunk) * HC + j] = v;
        }
}
/* hc_norm_tiled, the same bits out of it, a stream to 32 threads and a token to a block.  There a thread has one number and every group
 * of 32 of them costs ten exchanges, 6000 instructions a stream; here a thread has four neighbours, a group is 8 threads, and four groups
 * go through the same instruction.  The four sums of the injection are made by halves: at each step the threads share out what is
 * left to add, 15 exchanges for 16 numbers instead of 80.  The order of every addition is the one of `sum`. */
template<unsigned TYPE>
__device__ __forceinline__ void hc_quad(float *w, const char *row, unsigned i) {        /* the numbers i to i + 3, i a multiple of 4 */
    if (TYPE == 0) { const float4 v = *(const float4 *)(row + (uint64_t)i * 4); w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w; }
    else if (TYPE == 30) {
        const uint2 v = *(const uint2 *)(row + (uint64_t)i * 2);
        w[0] = __uint_as_float(v.x << 16); w[1] = __uint_as_float(v.x & 0xffff0000u); w[2] = __uint_as_float(v.y << 16); w[3] = __uint_as_float(v.y & 0xffff0000u);
    } else
        #pragma unroll
        for (unsigned c = 0; c < 4; c++) w[c] = value<TYPE>(row, i + c);
}
template<unsigned TYPE>
__global__ void hc_norm_quads(int8_t *q, float2 *qs, float *factor, float *inj, const float *R, const float *gamma, const char *wi, float eps) {
    enum { E = 2048, HC = 4, DIM = E * HC };
    const unsigned stream = threadIdx.x / 32, tok = blockIdx.x, lane = threadIdx.x & 31, all = 0xffffffffu;
    const float4 *const row = (const float4 *)(R + (uint64_t)tok * DIM + stream * E) + lane, *const scale = (const float4 *)(gamma + stream * E) + lane;
    float inv;
    {
        float c[4] = {};
        #pragma unroll
        for (unsigned r = 0; r < 16; r++) {
            const float4 x = row[r * 32];
            c[0] += x.x * x.x; c[1] += x.y * x.y; c[2] += x.z * x.z; c[3] += x.w * x.w;
        }
        #pragma unroll
        for (unsigned o = 4; o; o /= 2)
            #pragma unroll
            for (unsigned i = 0; i < 4; i++) c[i] += __shfl_xor_sync(all, c[i], o);
        const float s = (c[0] + c[2]) + (c[1] + c[3]);
        float ss = 0;
        #pragma unroll
        for (unsigned part = 0; part < 4; part++) ss += __shfl_sync(all, s, part * 8);
        inv = rsqrtf(ss / E + eps);
    }
    if (!lane) factor[(uint64_t)tok * HC + stream] = inv;
    const uint64_t eight = (uint64_t)(tok >> 3) * 2 * DIM;    /* words before these 8 columns */
    #pragma unroll 1
    for (unsigned chunk = 0; chunk < 8; chunk++) {
        float v[2][4], m[2];
        const unsigned at0 = stream * E + chunk * 256 + lane * 4;
        #pragma unroll
        for (unsigned r = 0; r < 2; r++) {
            const float4 x = row[(chunk * 2 + r) * 32], g = scale[(chunk * 2 + r) * 32];
            v[r][0] = x.x * inv * g.x; v[r][1] = x.y * inv * g.y; v[r][2] = x.z * inv * g.z; v[r][3] = x.w * inv * g.w;
            m[r] = fmaxf(fmaxf(fabsf(v[r][0]), fabsf(v[r][1])), fmaxf(fabsf(v[r][2]), fabsf(v[r][3])));
            #pragma unroll
            for (unsigned o = 4; o; o /= 2) m[r] = fmaxf(m[r], __shfl_xor_sync(all, m[r], o));
        }
        int t = 0;                                            /* two sums of at most 32 * 127, 16 bits each */
        #pragma unroll
        for (unsigned r = 0; r < 2; r++) {
            const float to = m[r] > 0.0f ? 127.0f / m[r] : 0.0f;
            uint32_t word = 0;
            #pragma unroll
            for (unsigned c = 0; c < 4; c++) {
                const int a = __float2int_rn(v[r][c] * to);
                word |= ((uint32_t)a & 255u) << (8 * c);
                t += r ? a * 65536 : a;
            }
            const unsigned w = (at0 + r * 128) / 4;
            ((uint32_t *)q)[eight + (w >> 4) * 128 + ((tok & 7) * 4 + (w & 3)) * 4 + ((w >> 2) & 3)] = word;
        }
        #pragma unroll
        for (unsigned o = 4; o; o /= 2) t += __shfl_xor_sync(all, t, o);
        if (!(lane & 7)) {
            const int low = (int16_t)(t & 0xffff), high = (t - low) / 65536;
            #pragma unroll
            for (unsigned r = 0; r < 2; r++) {
                const float d = m[r] * (1.0f / 127.0f);
                qs[(uint64_t)(tok >> 3) * (DIM / 4) + (at0 + r * 128) / 32 * 8 + (tok & 7)] = make_float2(d, d * (float)(r ? high : low));
            }
        }
        if (inj) {
            float acc[4][4], two[2][4], one[4];
            #pragma unroll
            for (unsigned j = 0; j < HC; j++) {
                float a[4], b[4];
                hc_quad<TYPE>(a, wi, j * DIM + at0); hc_quad<TYPE>(b, wi, j * DIM + at0 + 128);
                #pragma unroll
                for (unsigned c = 0; c < 4; c++) acc[j][c] = __fmaf_rn(b[c], v[1][c], __fmul_rn(a[c], v[0][c]));       /* written so: the compiler would round the other product */
            }
            /* numbers 16 apart, then 8, 4, 2, 1: threads 4, 2, 1 apart, then within a thread.  Who keeps what: the bits of the lane */
            #pragma unroll
            for (unsigned k = 0; k < 2; k++)
                #pragma unroll
                for (unsigned c = 0; c < 4; c++) two[k][c] = (lane & 4 ? acc[k + 2][c] : acc[k][c]) + __shfl_xor_sync(all, lane & 4 ? acc[k][c] : acc[k + 2][c], 4);
            #pragma unroll
            for (unsigned c = 0; c < 4; c++) one[c] = (lane & 2 ? two[1][c] : two[0][c]) + __shfl_xor_sync(all, lane & 2 ? two[0][c] : two[1][c], 2);
            const float x = (lane & 1 ? one[1] : one[0]) + __shfl_xor_sync(all, lane & 1 ? one[0] : one[1], 1),
                        y = (lane & 1 ? one[3] : one[2]) + __shfl_xor_sync(all, lane & 1 ? one[2] : one[3], 1);
            float s = x + y;
            s += __shfl_xor_sync(all, s, 1);
            float whole = 0;
            #pragma unroll
            for (unsigned part = 0; part < 4; part++) whole += __shfl_sync(all, s, part * 8 + (lane & 7));
            if (lane < 8 && !(lane & 1)) inj[((uint64_t)tok * HC * 8 + stream * 8 + chunk) * HC + lane / 2] = whole;
        }
    }
}
__global__ void hc_rows_from(float *dst, const float *up, const float *R, const float *factor, const float *gamma) {
    enum { E = 2048, HC = 4 };
    const unsigned d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    float v = 0;
    #pragma unroll
    for (unsigned s = 0; s < HC; s++) {
        const uint64_t i = ((uint64_t)t * HC + s) * E + d;
        const float xn = R[i] * factor[(uint64_t)t * HC + s] * gamma[s * E + d];
        v += sigmoid(up[i]) * xn;
    }
    dst[(uint64_t)t * E + d] = v / HC;
}

} // namespace qwen4_cuda

namespace qwen4_cuda {

#include "ds4_qwen4_conv.cuh"

__global__ void gdn_prep(float *qkv, float *a, float *b, const float *A, const float *bias,
                         unsigned Hk, unsigned Hv, unsigned D) {
    const unsigned h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const unsigned C = (2 * Hk + Hv) * D, npt = D / 32;
    float *q = qkv + (uint64_t)t * C + h * D + lane * npt, *k = q + Hk * D;
    float qs = 0, ks = 0;
    for (unsigned i = 0; i < npt; i++) { qs += q[i] * q[i]; ks += k[i] * k[i]; }
    qs = rsqrtf(sum(qs) + 1e-6f) * rsqrtf((float)D);
    ks = rsqrtf(sum(ks) + 1e-6f);
    for (unsigned i = 0; i < npt; i++) { q[i] *= qs; k[i] *= ks; }
    if (!h) for (unsigned j = lane; j < Hv; j += 32) {
        const uint64_t p = (uint64_t)t * Hv + j;
        a[p] = expf(A[j] * softplus(a[p] + bias[j]));
        b[p] = sigmoid(b[p]);
    }
}

/* One warp owns a state row across the whole chunk. In particular, MTP
 * snapshots contain the state after the requested token, not the final row. */
template<unsigned ROWS, unsigned D>
__device__ __forceinline__ void gdn_walk(float *out, const float *from, float *state, const float *qkv,
                         const float *a, const float *b, unsigned T, unsigned Hk,
                         unsigned Hv, float *snap, unsigned st,
                         float *snap2, unsigned st2) {
    const unsigned dv = (blockIdx.x * 4 + threadIdx.x / 32)*ROWS, h = blockIdx.y;
    if (dv >= D) return;
    const unsigned npt = D / 32, k0 = (threadIdx.x & 31) * npt, kh = h % Hk;
    const unsigned C = (2 * Hk + Hv) * D;
    const uint64_t idx = ((uint64_t)h * D + dv) * D + k0;
    float s[ROWS][4];
    #pragma unroll
    for (unsigned r = 0; r < ROWS; r++)
        #pragma unroll
        for (unsigned i = 0; i < npt; i++) s[r][i] = from[idx+(uint64_t)r*D+i];
    #pragma unroll 1
    for (unsigned t = 0; t < T; t++) {
        const float *q = qkv + (uint64_t)t * C + kh * D + k0, *k = q + Hk * D;
        /* Each lane needs four consecutive elements at D=128. Fetch them
         * together and reuse them across value rows. Views may be unaligned. */
        float qv[4], kv[4];
        if (D == 128 && ROWS == 2) {
            const float4 q4 = *(const float4 *)q, k4 = *(const float4 *)k;
            memcpy(qv, &q4, sizeof(q4));
            memcpy(kv, &k4, sizeof(k4));
        } else {
            #pragma unroll
            for (unsigned i = 0; i < npt; i++) { qv[i] = q[i]; kv[i] = k[i]; }
        }
        const float decay = a[(uint64_t)t * Hv + h], beta = b[(uint64_t)t * Hv + h];
        #pragma unroll
        for (unsigned r = 0; r < ROWS; r++) {
            const float v = qkv[(uint64_t)t*C+2*Hk*D+h*D+dv+r];
            float u = 0;
            #pragma unroll
            for (unsigned i = 0; i < npt; i++) { s[r][i] *= decay; u += s[r][i]*kv[i]; }
            const float delta = (v-sum(u))*beta;
            float o = 0;
            #pragma unroll
            for (unsigned i = 0; i < npt; i++) { s[r][i] += kv[i]*delta; o += s[r][i]*qv[i]; }
            o = sum(o);
            if (out && !(threadIdx.x&31)) out[((uint64_t)t*Hv+h)*D+dv+r] = o;
            if (snap && t == st) for (unsigned i = 0; i < npt; i++) snap[idx+(uint64_t)r*D+i] = s[r][i];
            if (snap2 && t == st2) for (unsigned i = 0; i < npt; i++) snap2[idx+(uint64_t)r*D+i] = s[r][i];
        }
    }
    #pragma unroll
    for (unsigned r = 0; r < ROWS; r++)
        #pragma unroll
        for (unsigned i = 0; i < npt; i++) state[idx+(uint64_t)r*D+i] = s[r][i];
}

template<unsigned ROWS, unsigned D>
__global__ void gdn_scan(float *out, const float *from, float *state, const float *qkv,
                         const float *a, const float *b, unsigned T, unsigned Hk,
                         unsigned Hv, float *snap, unsigned st, float *snap2, unsigned st2) {
    gdn_walk<ROWS,D>(out,from,state,qkv,a,b,T,Hk,Hv,snap,st,snap2,st2);
}

/* The same for D = 128, four rows a warp: the four sums over the lanes are made together, a lane keeping the half it is asked
 * for at each of the first two exchanges.  The tree of the additions is that of `sum`, so the bits are those of gdn_walk; the
 * exchanges, which set the pace, go from 40 to 16 for four rows.  A block has two warps, the grid 16 of them by head. */
__global__ void gdn_scan_four(float *out, const float *from, float *state, const float *qkv,
                              const float *a, const float *b, unsigned T, unsigned Hk,
                              unsigned Hv, float *snap, unsigned st, float *snap2, unsigned st2) {
    enum { D = 128, ROWS = 4 };
    const unsigned lane = threadIdx.x & 31, dv = (blockIdx.x * 2 + threadIdx.x / 32) * ROWS, h = blockIdx.y, kh = h % Hk;
    const unsigned mine = lane >> 3;                         /* the row whose sum ends in this lane */
    const uint64_t idx = ((uint64_t)h * D + dv) * D + lane * 4, C = (2 * Hk + Hv) * D;
    const auto four = [&](const float (&x)[ROWS]) {
        const bool up = lane & 16, right = lane & 8;
        const float y0 = (up ? x[2] : x[0]) + __shfl_xor_sync(0xffffffff, up ? x[0] : x[2], 16);
        const float y1 = (up ? x[3] : x[1]) + __shfl_xor_sync(0xffffffff, up ? x[1] : x[3], 16);
        float z = (right ? y1 : y0) + __shfl_xor_sync(0xffffffff, right ? y0 : y1, 8);
        z += __shfl_xor_sync(0xffffffff, z, 4); z += __shfl_xor_sync(0xffffffff, z, 2); z += __shfl_xor_sync(0xffffffff, z, 1);
        return z;
    };
    float s[ROWS][4];
    #pragma unroll
    for (unsigned r = 0; r < ROWS; r++) { const float4 x = *(const float4 *)(from + idx + (uint64_t)r*D); s[r][0] = x.x; s[r][1] = x.y; s[r][2] = x.z; s[r][3] = x.w; }
    const auto keep = [&](float *to) {
        #pragma unroll
        for (unsigned r = 0; r < ROWS; r++) *(float4 *)(to + idx + (uint64_t)r*D) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
    };
    const float *q = qkv + kh * D + lane * 4, *v = qkv + 2 * Hk * D + h * D + dv + mine;
    float *o = out + (uint64_t)h * D + dv + mine;
    #pragma unroll 1
    for (unsigned t = 0; t < T; t++, q += C, v += C, o += (uint64_t)Hv * D) {
        const float4 q4 = *(const float4 *)q, k4 = *(const float4 *)(q + Hk * D);
        const float qv[4] = {q4.x, q4.y, q4.z, q4.w}, kv[4] = {k4.x, k4.y, k4.z, k4.w};
        const float decay = a[(uint64_t)t * Hv + h], beta = b[(uint64_t)t * Hv + h], value = *v;
        float u[ROWS], w[ROWS];
        #pragma unroll
        for (unsigned r = 0; r < ROWS; r++) {
            u[r] = 0;
            #pragma unroll
            for (unsigned i = 0; i < 4; i++) { s[r][i] *= decay; u[r] += s[r][i]*kv[i]; }
        }
        const float delta = (value - four(u)) * beta;
        #pragma unroll
        for (unsigned r = 0; r < ROWS; r++) {
            const float d = __shfl_sync(0xffffffff, delta, 8 * r);
            w[r] = 0;
            #pragma unroll
            for (unsigned i = 0; i < 4; i++) { s[r][i] += kv[i]*d; w[r] += s[r][i]*qv[i]; }
        }
        const float y = four(w);
        if (!(lane & 7)) *o = y;
        if (snap && t == st) keep(snap);
        if (snap2 && t == st2) keep(snap2);
    }
    keep(state);
}

/* A verified block kept its first rows only: every layer walks them again from the state before the block. */
struct rewind_layers {
    const float *from[48], *qkv[48], *a[48], *b[48], *hist_from[48], *raw[48];
    float *state[48], *hist[48];
};
template<unsigned D>
__global__ void gdn_rewind(const rewind_layers r, unsigned T, unsigned Hk, unsigned Hv) {
    const unsigned l = blockIdx.z;
    gdn_walk<1,D>(NULL,r.from[l],r.state[l],r.qkv[l],r.a[l],r.b[l],T,Hk,Hv,NULL,0,NULL,0);
}
/* The last H rows of (history, first T rows of raw). */
__global__ void roll_history(const rewind_layers r, unsigned T, unsigned H, unsigned C) {
    const unsigned c = blockIdx.x*blockDim.x + threadIdx.x, l = blockIdx.y;
    if (c >= C) return;
    float v[9];
    for (unsigned i = 0; i < H; i++) v[i] = i + T < H ? r.hist_from[l][(uint64_t)(i + T)*C + c] : r.raw[l][(uint64_t)(i + T - H)*C + c];
    for (unsigned i = 0; i < H; i++) r.hist[l][(uint64_t)i*C + c] = v[i];
}

__global__ void gdn_out(float *o, const float *z, const float *w, unsigned H, unsigned D, float eps, int8_t *q8, float2 *qs) {
    const unsigned h = blockIdx.x, t = blockIdx.y, npt = D / 32, k0 = threadIdx.x * npt;
    const uint64_t idx = ((uint64_t)t * H + h) * D + k0;
    float ss = 0;
    for (unsigned i = 0; i < npt; i++) ss += o[idx + i] * o[idx + i];
    const float r = rsqrtf(sum(ss) / D + eps);
    float v[4];
    for (unsigned i = 0; i < npt; i++) o[idx + i] = v[i] = o[idx + i] * r * w[k0 + i] * sigmoid(z[idx + i]);
    if (q8) quantized<4>(v, idx, q8, qs);                    /* D = 128 only */
}

__global__ void ngram_gate(float *gated, float *normed, const float *R, const float *key,
                           const float *val, const float *gk, const float *gq, const float *gc,
                           unsigned E, unsigned hc, float eps) {
    const unsigned s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const uint64_t base = ((uint64_t)t * hc + s) * E;
    __shared__ float red[32];
    float sk = 0, sq = 0;
    for (unsigned i = tid; i < E; i += blockDim.x) { sk += key[base + i] * key[base + i]; sq += R[base + i] * R[base + i]; }
    const float ik = rsqrtf(block_sum(sk, red) / E + eps);
    const float iq = rsqrtf(block_sum(sq, red) / E + eps);
    float dot = 0;
    for (unsigned i = tid; i < E; i += blockDim.x)
        dot += (key[base + i] * ik * gk[s * E + i]) * (R[base + i] * iq * gq[s * E + i]);
    const float a = block_sum(dot, red) * rsqrtf((float)E);
    const float mag = sqrtf(fmaxf(fabsf(a), 1e-6f));
    const float gate = sigmoid(a > 0 ? mag : a < 0 ? -mag : 0);
    float ss = 0;
    for (unsigned i = tid; i < E; i += blockDim.x) {
        const float v = gate * val[(uint64_t)t * E + i];
        gated[base + i] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, red) / E + eps);
    for (unsigned i = tid; i < E; i += blockDim.x) normed[base + i] = gated[base + i] * inv * gc[s * E + i];
}

__global__ void ngram_conv(float *R, const float *gated, const float *normed, float *history,
                           const char *w, unsigned type, unsigned T, unsigned C, unsigned K,
                           unsigned dilation, float *snap, unsigned st, float *snap2, unsigned st2) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const unsigned H = (K - 1) * dilation;
    float hist[9], taps[4];
    for (unsigned i = 0; i < H; i++) hist[i] = history[(uint64_t)i * C + c];
    for (unsigned i = 0; i < K; i++) taps[i] = scalar(w, c * K + i, type);
    for (unsigned t = 0; t < T; t++) {
        const uint64_t p = (uint64_t)t * C + c;
        const float cur = normed[p];
        float v = taps[K - 1] * cur;
        for (unsigned i = 0; i < K - 1; i++) v += taps[i] * hist[i * dilation];
        for (unsigned i = 0; i + 1 < H; i++) hist[i] = hist[i + 1];
        hist[H - 1] = cur;
        R[p] += gated[p] + silu(v);
        if (snap && t == st) for (unsigned i = 0; i < H; i++) snap[(uint64_t)i * C + c] = hist[i];
        if (snap2 && t == st2) for (unsigned i = 0; i < H; i++) snap2[(uint64_t)i * C + c] = hist[i];
    }
    for (unsigned i = 0; i < H; i++) history[(uint64_t)i * C + c] = hist[i];
}

} // namespace qwen4_cuda

extern "C" int ds4_gpu_qwen4_conv_stream_tensor(ds4_gpu_tensor *x, ds4_gpu_tensor *history,
        const void *map, uint64_t size, uint64_t offset, uint32_t T, uint32_t C, uint32_t K, bool activate) {
    using namespace qwen4_cuda;
    if (!T || !C || K < 2 || K > 4 || !tensor(x, (uint64_t)T * C * 4) || !tensor(history, (uint64_t)(K - 1) * C * 4)) return 0;
    const char *w = weight(map, size, offset, (uint64_t)C * K * 4);
    if (!w) return 0;
    return launch_conv((float *)x->ptr, (float *)history->ptr,
        (const float *)w, T, C, K, activate, NULL, UINT_MAX, NULL, UINT_MAX);
}

extern "C" int ds4_gpu_qwen4_gdn_prep_tensor(ds4_gpu_tensor *qkv, ds4_gpu_tensor *a, ds4_gpu_tensor *b,
        const void *map, uint64_t size, uint64_t ao, uint64_t bo, uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t D) {
    using namespace qwen4_cuda;
    if (!T || !Hk || !Hv || D < 32 || D > 128 || D % 32 ||
        !tensor(qkv, (uint64_t)T * (2 * Hk + Hv) * D * 4) ||
        !tensor(a, (uint64_t)T * Hv * 4) || !tensor(b, (uint64_t)T * Hv * 4)) return 0;
    const char *A = weight(map, size, ao, (uint64_t)Hv * 4), *bias = weight(map, size, bo, (uint64_t)Hv * 4);
    if (!A || !bias) return 0;
    gdn_prep<<<dim3(Hk, T), 32, 0, cuda_decode_stream()>>>((float *)qkv->ptr,
        (float *)a->ptr, (float *)b->ptr, (const float *)A, (const float *)bias, Hk, Hv, D);
    return launched();
}

extern "C" void ds4_gpu_qwen4_set_verify_rows_exact(bool on) { (void)on; }

extern "C" int ds4_gpu_qwen4_gdn_scan_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *state,
        const ds4_gpu_tensor *qkv, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
        uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t D,
        ds4_gpu_tensor *snap, uint32_t st, ds4_gpu_tensor *snap2, uint32_t st2) {
    using namespace qwen4_cuda;
    const uint64_t bytes = (uint64_t)Hv * D * D * 4;
    if (!T || !Hk || !Hv || Hv % Hk || D < 32 || D > 128 || D % 32 ||
        !tensor(out, (uint64_t)T * Hv * D * 4) || !tensor(state, bytes) ||
        !tensor(qkv, (uint64_t)T * (2 * Hk + Hv) * D * 4) ||
        !tensor(a, (uint64_t)T * Hv * 4) || !tensor(b, (uint64_t)T * Hv * 4) ||
        (snap && !tensor(snap, bytes)) || (snap2 && !tensor(snap2, bytes))) return 0;
#define QWEN_GDN(ROWS, DIM) gdn_scan<ROWS,DIM><<<dim3((DIM+4*ROWS-1)/(4*ROWS),Hv),128,0,cuda_decode_stream()>>>((float *)out->ptr, \
        (const float *)state->ptr,(float *)state->ptr,(const float *)qkv->ptr,(const float *)a->ptr,(const float *)b->ptr, \
        T,Hk,Hv,snap ? (float *)snap->ptr : NULL,st,snap2 ? (float *)snap2->ptr : NULL,st2)
#define QWEN_GDN_DIM(DIM) case DIM: if (T > 8) { QWEN_GDN(4,DIM); } else { QWEN_GDN(1,DIM); } break
    /* Two rows per warp leave more independent warps to hide the latency
     * of the recurrent update. Each row still uses the same reduction. */
    static const bool by_four = [] { const char *v = getenv("DS4_QWEN4_GDN_FOUR"); return !v || !*v || atoi(v); }();     /* 0: two rows a warp, the same bits */
    if (D == 128 && T > 8 && !((uintptr_t)qkv->ptr & 15) && by_four) {
        gdn_scan_four<<<dim3(16, Hv), 64, 0, cuda_decode_stream()>>>((float *)out->ptr, (const float *)state->ptr, (float *)state->ptr,
            (const float *)qkv->ptr, (const float *)a->ptr, (const float *)b->ptr, T, Hk, Hv, snap ? (float *)snap->ptr : NULL, st, snap2 ? (float *)snap2->ptr : NULL, st2);
    } else if (D == 128 && T > 8 && !((uintptr_t)qkv->ptr & 15)) {
        QWEN_GDN(2,128);
    } else {
        switch (D) { QWEN_GDN_DIM(32); QWEN_GDN_DIM(64); QWEN_GDN_DIM(96); QWEN_GDN_DIM(128); }
    }
#undef QWEN_GDN_DIM
#undef QWEN_GDN
    return launched();
}

extern "C" int ds4_gpu_qwen4_gdn_out_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *z,
        const void *map, uint64_t size, uint64_t off, uint32_t T, uint32_t H, uint32_t D, float eps) {
    using namespace qwen4_cuda;
    const uint64_t n = (uint64_t)T * H * D;
    if (!n || D < 32 || D > 128 || D % 32 || !tensor(out, n * 4) || !tensor(z, n * 4)) return 0;
    const char *w = weight(map, size, off, (uint64_t)D * 4);
    if (!w) return 0;
    int8_t *q8 = NULL; float2 *qs = NULL;
    if (D == 128) m5iq_make(IQ_BLOCK_OUT, (const float *)out->ptr, (int)T, (int)(H * D), &q8, &qs); else m5iq_spoil((const float *)out->ptr);
    gdn_out<<<dim3(H, T), 32, 0, cuda_decode_stream()>>>((float *)out->ptr, (const float *)z->ptr, (const float *)w, H, D, eps, q8, qs);
    return launched();
}

extern "C" int ds4_gpu_qwen4_ple_gate_tensor(ds4_gpu_tensor *gated, ds4_gpu_tensor *normed,
        const ds4_gpu_tensor *R, const ds4_gpu_tensor *key, const ds4_gpu_tensor *val,
        const void *map, uint64_t size, uint64_t ko, uint64_t qo, uint64_t co,
        uint32_t T, uint32_t E, uint32_t hc, float eps) {
    using namespace qwen4_cuda;
    const uint64_t bytes = (uint64_t)T * E * hc * 4, wb = (uint64_t)E * hc * 4;
    if (!T || !E || !hc || hc > 4 || !tensor(gated, bytes) || !tensor(normed, bytes) ||
        !tensor(R, bytes) || !tensor(key, bytes) || !tensor(val, (uint64_t)T * E * 4)) return 0;
    const char *gk = weight(map, size, ko, wb), *gq = weight(map, size, qo, wb), *gc = weight(map, size, co, wb);
    if (!gk || !gq || !gc) return 0;
    ngram_gate<<<dim3(hc, T), 128, 0, cuda_decode_stream()>>>((float *)gated->ptr, (float *)normed->ptr,
        (const float *)R->ptr, (const float *)key->ptr, (const float *)val->ptr,
        (const float *)gk, (const float *)gq, (const float *)gc, E, hc, eps);
    return launched();
}

extern "C" int ds4_gpu_qwen4_ple_conv_tensor(ds4_gpu_tensor *R, const ds4_gpu_tensor *gated,
        const ds4_gpu_tensor *normed, ds4_gpu_tensor *history, const void *map, uint64_t size,
        uint64_t off, uint32_t type, uint32_t T, uint32_t C, uint32_t K, uint32_t dilation,
        ds4_gpu_tensor *snap, uint32_t st, ds4_gpu_tensor *snap2, uint32_t st2) {
    using namespace qwen4_cuda;
    const uint64_t n = (uint64_t)T * C * 4, hb = (uint64_t)(K - 1) * dilation * C * 4;
    if (!T || !C || K < 2 || K > 4 || !dilation || dilation > 3 ||
        (type != 0 && type != 1 && type != 30) || !tensor(R, n) || !tensor(gated, n) || !tensor(normed, n) ||
        !tensor(history, hb) || (snap && !tensor(snap, hb)) || (snap2 && !tensor(snap2, hb))) return 0;
    const char *w = weight(map, size, off, row_bytes(type, (uint64_t)C * K));
    if (!w) return 0;
    ngram_conv<<<(C + 255) / 256, 256, 0, cuda_decode_stream()>>>((float *)R->ptr,
        (const float *)gated->ptr, (const float *)normed->ptr, (float *)history->ptr, w, type, T, C, K,
        dilation, snap ? (float *)snap->ptr : NULL, st, snap2 ? (float *)snap2->ptr : NULL, st2);
    return launched();
}

extern "C" int ds4_gpu_qwen4_hc_norm_tensor(ds4_gpu_tensor *xn, ds4_gpu_tensor *inj,
        const ds4_gpu_tensor *R, const void *map, uint64_t size, uint64_t go, uint64_t io,
        uint32_t type, uint32_t T, uint32_t E, uint32_t hc, uint32_t ni, float eps) {
    using namespace qwen4_cuda;
    const uint64_t n = (uint64_t)T * E * hc;
    if (!T || !E || !hc || hc > 8 || ni > 4 ||
        !tensor(xn, n * 4) || !tensor(R, n * 4) ||
        (ni && !tensor(inj, (uint64_t)T * hc * 8 * ni * 4))) return 0;
    const char *gamma = weight(map, size, go, (uint64_t)E * hc * 4);
    const char *wi = ni ? weight(map, size, io, row_bytes(type, (uint64_t)E * hc) * ni) : gamma;
    if (!gamma || !wi || (type != 0 && type != 1 && type != 8 && type != 30)) return 0;
    if (T > 8) {
#define QWEN_HC_NORM(TYPE) hc_norm_prefill<TYPE><<<dim3(hc,T),256,0,cuda_decode_stream()>>>((float *)xn->ptr, \
        ni ? (float *)inj->ptr : NULL,(const float *)R->ptr,(const float *)gamma,wi,E,hc,ni,eps)
        if (type == 0) { QWEN_HC_NORM(0); }
        else if (type == 1) { QWEN_HC_NORM(1); }
        else if (type == 30) { QWEN_HC_NORM(30); }
        else { QWEN_HC_NORM(8); }
#undef QWEN_HC_NORM
        return launched();
    }
    hc_norm<<<dim3(hc * 8, T), 128, 0, cuda_decode_stream()>>>((float *)xn->ptr,
        ni ? (float *)inj->ptr : NULL, (const float *)R->ptr, (const float *)gamma, wi, type, E, hc, ni, eps);
    return launched();
}

extern "C" int ds4_gpu_qwen4_hc_gate_mix_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *xn, const ds4_gpu_tensor *lo, const void *map, uint64_t size,
        uint64_t offset, uint32_t type, uint32_t T, uint32_t E, uint32_t hc, uint32_t rank) {
    using namespace qwen4_cuda;
    if (!T || !E || !hc || hc > 4 || !rank || !tensor(out, (uint64_t)T * E * 4) ||
        !tensor(xn, (uint64_t)T * E * hc * 4) || !tensor(lo, (uint64_t)T * rank * 4)) return 0;
    if (qx_active() && E == QX_WIDTH && hc == 4 && rank == 256) {
        qx_set_stream(cuda_decode_stream());
        const int r = qx_mix((float *)out->ptr, (const float *)xn->ptr, (const float *)lo->ptr, map, offset, T);
        if (r >= 0) return r;
    }
    m5iq_spoil((const float *)out->ptr);
    const char *w = weight(map, size, offset, row_bytes(type, rank) * E * hc);
    if (!w || (type != 0 && type != 1 && type != 8 && type != 30)) return 0;
#define QWEN_HC(TYPE) hc_mix<TYPE><<<dim3((E + 3) / 4, T),128,0,cuda_decode_stream()>>>((float *)out->ptr, \
        (const float *)xn->ptr,(const float *)lo->ptr,w,E,hc,rank,row_bytes(TYPE,rank))
    if (type == 0) { QWEN_HC(0); }
    else if (type == 1) { QWEN_HC(1); }
    else if (type == 30) { QWEN_HC(30); }
    else { QWEN_HC(8); }
#undef QWEN_HC
    return launched();
}

extern "C" int ds4_gpu_qwen4_hc_combine_tensor(ds4_gpu_tensor *R,
        const ds4_gpu_tensor *out, const ds4_gpu_tensor *inj, uint32_t T, uint32_t E, uint32_t hc) {
    using namespace qwen4_cuda;
    if (!T || !E || !hc || hc > 4 || !tensor(R, (uint64_t)T * E * hc * 4) ||
        !tensor(out, (uint64_t)T * E * 4) || !tensor(inj, (uint64_t)T * hc * hc * 8 * 4)) return 0;
    hc_combine<<<dim3((E + 255) / 256, T), 256, 0, cuda_decode_stream()>>>(
        (float *)R->ptr, (const float *)out->ptr, (const float *)inj->ptr, E, hc);
    return launched();
}

/* hc_step: see the kernel.  The caller falls back on the separate kernels when this returns -1. */
extern "C" int ds4_gpu_qwen4_hc_step_tensor(ds4_gpu_tensor *xn, ds4_gpu_tensor *inj, ds4_gpu_tensor *R, const ds4_gpu_tensor *old,
        const ds4_gpu_tensor *blk, const ds4_gpu_tensor *part, const ds4_gpu_tensor *weights, const ds4_gpu_tensor *sg,
        const void *map, uint64_t size, uint64_t go, uint64_t io, uint32_t type, bool inject, uint32_t T, float eps) {
    using namespace qwen4_cuda;
    const uint64_t n = (uint64_t)T * 8192 * 4, ib = (uint64_t)T * 128 * 4;
    if (!T || !tensor(xn, n) || !tensor(R, n) || (inject && !tensor(inj, ib)) || (old && !tensor(old, ib)) || (inject && old && inj->ptr == old->ptr) ||
        (old && !blk && (!tensor(part, (uint64_t)T * 9 * 2048 * 4) || !tensor(weights, (uint64_t)T * 32) || !tensor(sg, (uint64_t)T * 4))) ||
        (blk && !tensor(blk, (uint64_t)T * 2048 * 4))) return 0;
    const char *gamma = weight(map, size, go, 8192 * 4), *wi = inject ? weight(map, size, io, row_bytes(type, 8192) * 4) : NULL;
    if (!gamma || (inject && !wi)) return 0;
    int8_t *q8 = NULL; float2 *qs = NULL;
    m5iq_make(IQ_WIDE_ROWS, (const float *)xn->ptr, (int)T, 8192, &q8, &qs);
#define QWEN_HC_STEP(TYPE) hc_step<TYPE><<<dim3(4, T), 1024, 0, cuda_decode_stream()>>>((float *)xn->ptr, inject ? (float *)inj->ptr : NULL, (float *)R->ptr, \
        old ? (const float *)old->ptr : NULL, blk ? (const float *)blk->ptr : NULL, part ? (const float *)part->ptr : NULL, \
        weights ? (const float *)weights->ptr : NULL, sg ? (const float *)sg->ptr : NULL, (const float *)gamma, wi, eps, q8, qs)
    switch (inject ? type : 8u) {
    case 0: QWEN_HC_STEP(0); break;
    case 1: QWEN_HC_STEP(1); break;
    case 8: QWEN_HC_STEP(8); break;
    case 30: QWEN_HC_STEP(30); break;
    default: return 0;
    }
#undef QWEN_HC_STEP
    return launched();
}
/* The router of a decoded layer: 256 rows of F32, 8 choices. */
extern "C" int ds4_gpu_qwen4_pair_reserve(uint32_t rows, uint32_t stride) { return qwen4_cuda::pair_place(((uint64_t)(rows / 2 + 1) * 2 * stride + rows / 2 + 1) * 4); }
/* CUDA loads the kernels of a source file, and cuBLAS its own, when the first of them runs: 190 ms in the middle of the first
 * prompt of a server.  Here each of them runs once on zeros, `rows` by `rows` as the router of a prompt does.  Without the
 * place for that, the first prompt loads them */
extern "C" int ds4_gpu_qwen4_ready(uint32_t rows) {
    using namespace qwen4_cuda;
    const unsigned K = 2048, M = 256;
    const uint64_t n = ((uint64_t)M + rows) * K + (uint64_t)rows * M;
    float *t = NULL;
    if (!rows || cudaMalloc(&t, n * 4) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    const float one = 1, zero = 0;
    fill_f32_kernel<<<(n + 255) / 256, 256, 0, cuda_decode_stream()>>>(t, n, 0.0f);
    int ok = launched() && cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0), CUBLAS_OP_T, CUBLAS_OP_N, M, rows, K, &one, t, CUDA_R_32F, K,
        t + (uint64_t)M * K, CUDA_R_32F, K, &zero, t + ((uint64_t)M + rows) * K, CUDA_R_32F, M, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT), "Qwen4 first product");
    ok = cudaDeviceSynchronize() == cudaSuccess && ok;
    (void)cudaFree(t);
    return ok && m5iq_ready() && qx_ready() && qd_ready();
}

extern "C" int ds4_gpu_qwen4_route_tensor(ds4_gpu_tensor *sel, ds4_gpu_tensor *weights, ds4_gpu_tensor *sg, ds4_gpu_tensor *logits,
        const ds4_gpu_tensor *x, const void *map, uint64_t size, uint64_t off, uint64_t shared, uint32_t T) {
    using namespace qwen4_cuda;
    if (!T || !tensor(sel, (uint64_t)T * 32) || !tensor(weights, (uint64_t)T * 32) || !tensor(sg, (uint64_t)T * 4) ||
        !tensor(logits, (uint64_t)T * 1024) || !tensor(x, (uint64_t)T * 8192)) return 0;
    const char *w = weight(map, size, off, (uint64_t)256 * 2048 * 4), *g = weight(map, size, shared, 2048 * 4);
    if (!w || !g || ((uintptr_t)w & 15) || ((uintptr_t)x->ptr & 15)) return 0;
    int *const count = m5iq_counts();
    if (!count || T > 8) return 0;
    route<<<dim3(64, T), 256, 0, cuda_decode_stream()>>>((float *)logits->ptr, (const float *)w, (const float *)x->ptr, count,
        (int *)sel->ptr, (float *)weights->ptr, (const float *)g, (float *)sg->ptr);
    return launched();
}

extern "C" int ds4_gpu_qwen4_hc_lo_act_tensor(ds4_gpu_tensor *dst,
        const ds4_gpu_tensor *src, uint32_t T, uint32_t hc, uint32_t rank) {
    using namespace qwen4_cuda;
    const uint64_t n = (uint64_t)T * rank;
    if (!n || !hc || !tensor(dst, n * 4) || !tensor(src, n * 4)) return 0;
    hc_lo<<<(n + 255) / 256, 256, 0, cuda_decode_stream()>>>((float *)dst->ptr, (const float *)src->ptr, n, hc);
    return launched();
}

extern "C" int ds4_gpu_qwen4_hc_mix_rows_tensor(ds4_gpu_tensor *dst,
        const ds4_gpu_tensor *up, const ds4_gpu_tensor *xn, uint32_t T, uint32_t E, uint32_t hc) {
    using namespace qwen4_cuda;
    if (!T || !E || !hc || hc > 4 || !tensor(dst, (uint64_t)T * E * 4) ||
        !tensor(up, (uint64_t)T * hc * E * 4) || !tensor(xn, (uint64_t)T * hc * E * 4)) return 0;
    hc_rows<<<dim3((E + 255) / 256, T), 256, 0, cuda_decode_stream()>>>(
        (float *)dst->ptr, (const float *)up->ptr, (const float *)xn->ptr, E, hc);
    return launched();
}

namespace qwen4_cuda {
static int hc_norm_launch(bool quads, int8_t *q, float2 *qs, float *factor, float *inj, const float *R, const float *gamma, const char *wi, uint32_t itype, uint32_t T, float eps) {
    quads = quads && !(((uintptr_t)R | (uintptr_t)gamma | (uintptr_t)q) & 15) && !((uintptr_t)wi & (itype ? 7 : 15));
#define QWEN_HC_TILED(TYPE) do { if (quads) hc_norm_quads<TYPE><<<T, 128, 0, cuda_decode_stream()>>>(q, qs, factor, inj, R, gamma, wi, eps); \
        else hc_norm_tiled<TYPE><<<dim3(4, T), 256, 0, cuda_decode_stream()>>>(q, qs, factor, inj, R, gamma, wi, eps); } while (0)
    switch (inj ? itype : 8u) {
    case 0: QWEN_HC_TILED(0); break;
    case 1: QWEN_HC_TILED(1); break;
    case 30: QWEN_HC_TILED(30); break;
    default: QWEN_HC_TILED(8); break;
    }
#undef QWEN_HC_TILED
    return launched();
}
} // namespace qwen4_cuda

/* The first kernel of the mixer alone, for test_qwen4_kv: int8 columns by 8 (T * 8192 bytes, T a multiple of 8), their steps and sums
 * (T * 256 pairs), 4 factors and 128 sums of the injection a token.  weights: 32768 numbers of the type itype.  quads: which kernel */
extern "C" int ds4_gpu_qwen4_hc_norm_prompt_tensor(ds4_gpu_tensor *q, ds4_gpu_tensor *steps, ds4_gpu_tensor *factor, ds4_gpu_tensor *inj,
        const ds4_gpu_tensor *R, const ds4_gpu_tensor *gamma, const ds4_gpu_tensor *weights, uint32_t itype, uint32_t T, float eps, bool quads) {
    using namespace qwen4_cuda;
    const uint64_t n = (uint64_t)T * 8192;
    if (!T || T % 8 || (itype != 0 && itype != 8 && itype != 30) || !tensor(q, n) || !tensor(steps, n / 32 * 8) || !tensor(factor, (uint64_t)T * 16) || !tensor(inj, (uint64_t)T * 512) ||
        !tensor(R, n * 4) || !tensor(gamma, 8192 * 4) || !tensor(weights, row_bytes(itype, 8192) * 4)) return 0;
    return hc_norm_launch(quads, (int8_t *)q->ptr, (float2 *)steps->ptr, (float *)factor->ptr, (float *)inj->ptr, (const float *)R->ptr, (const float *)gamma->ptr, (const char *)weights->ptr, itype, T, eps);
}

/* The whole mixer of a prompt: norm, down, gate, up, sum of the streams.  -1: not for this shape, the caller goes by the separate kernels.
 * xn: room for the factors of the streams and for the sums of the first product, nothing else is written there.  DS4_QWEN4_HC_FOUR=0: the
 * first product as one matrix, then the bits are those of the separate kernels. */
extern "C" int ds4_gpu_qwen4_hc_prompt_tensor(ds4_gpu_tensor *mixed, ds4_gpu_tensor *inj, const ds4_gpu_tensor *R, ds4_gpu_tensor *xn,
        ds4_gpu_tensor *lo, ds4_gpu_tensor *act, ds4_gpu_tensor *up, const void *map, uint64_t size, uint64_t go, uint64_t io, uint32_t itype,
        uint64_t downo, uint64_t upo, uint32_t T, uint32_t E, uint32_t hc, uint32_t rank, float eps) {
    using namespace qwen4_cuda;
    static const bool on = [] { const char *v = getenv("DS4_QWEN4_HC_PROMPT"); return !v || !*v || atoi(v); }();        /* 0: the separate kernels, the same bits */
    const uint64_t n = (uint64_t)T * 8192 * 4;
    int down_type = 0, up_type = 0;
    const void *dw = NULL;
    if (!on || !qx_active() || T <= 16 || E != 2048 || hc != 4 || rank != 256 || !xn || !(dw = qx_find(map, downo, 1, &down_type)) || !qx_find(map, upo, 1, &up_type) ||
        down_type != M5R_BASE + M5R_Q8_0 || !up_type) return -1;
    if (!tensor(mixed, (uint64_t)T * E * 4) || (inj && !tensor(inj, (uint64_t)T * 128 * 4)) || !tensor(R, n) || !tensor(xn, (uint64_t)T * (16 + 4096)) ||
        !tensor(lo, (uint64_t)T * rank * 4) || !tensor(act, (uint64_t)T * rank * 4) || !tensor(up, n)) return 0;
    const char *gamma = weight(map, size, go, 8192 * 4), *wi = inj ? weight(map, size, io, row_bytes(itype, 8192) * 4) : NULL;
    if (!gamma || (inj && !wi)) return 0;
    if (inj && itype != 0 && itype != 1 && itype != 8 && itype != 30) return -1;
    int8_t *q; float2 *qs;
    if (!m5iq_tiled((const float *)xn->ptr, (int)T, 8192, &q, &qs)) return -1;
    static const bool quads = [] { const char *v = getenv("DS4_QWEN4_HC_NORM"); return !v || !*v || atoi(v); }();        /* 0: hc_norm_tiled, the same bits */
    if (!hc_norm_launch(quads, q, qs, (float *)xn->ptr, inj ? (float *)inj->ptr : NULL, (const float *)R->ptr, (const float *)gamma, wi, itype, T, eps)) return 0;
    qx_set_stream(cuda_decode_stream());
    /* down: 256 rows of 8192 columns, a stream at a time, their sums in xn after the factors, or as one matrix */
    static const bool four = [] { const char *v = getenv("DS4_QWEN4_HC_FOUR"); return !v || !*v || atoi(v); }();
    const qx_part down = {downo, rank, (float *)lo->ptr}, wide = {upo, 8192, (float *)up->ptr};
    if (four) {
        const m5iq_part p = {dw, (float *)xn->ptr + (uint64_t)T * 4, M5R_Q8_0, (int)rank};
        if (!m5iq_parts(4, p, (const float *)xn->ptr, (int)T, 8192, cuda_decode_stream())) return 0;
        hc_lo_four<<<(T * rank + 255) / 256, 256, 0, cuda_decode_stream()>>>((float *)act->ptr, p.out, (uint64_t)T * rank, hc);
    } else {
        if (qx_dense(1, &down, (const float *)xn->ptr, map, T, 8192) != 1) return 0;
        hc_lo<<<(T * rank + 255) / 256, 256, 0, cuda_decode_stream()>>>((float *)act->ptr, (const float *)lo->ptr, (uint64_t)T * rank, hc);
    }
    if (qx_dense(1, &wide, (const float *)act->ptr, map, T, rank) != 1) return 0;
    hc_rows_from<<<dim3(8, T), 256, 0, cuda_decode_stream()>>>((float *)mixed->ptr, (const float *)up->ptr, (const float *)R->ptr, (const float *)xn->ptr, (const float *)gamma);
    return launched();
}

extern "C" void ds4_gpu_qwen4_set_rope(const float *freq, uint32_t n, float scale) {
    qwen4_cuda::rope_set = freq != NULL;
    qwen4_cuda::rope_scale = freq ? scale : 1;
    memset(qwen4_cuda::rope_freq, 0, sizeof(qwen4_cuda::rope_freq));
    if (freq) memcpy(qwen4_cuda::rope_freq, freq, std::min(n, 32u) * sizeof(float));
}

/* The form of the caches given to the functions below, see k_q8. */
extern "C" void ds4_gpu_qwen4_set_kv_forms(int k_8bit, int v_8bit, int ring) {
    qwen4_cuda::k_q8 = k_8bit != 0; qwen4_cuda::v_q8 = v_8bit != 0; qwen4_cuda::ik_ring = ring != 0;
}

/* Before the launches of a pass of `rows` tokens at `pos`: the kernels of the attention read the position on the card. */
extern "C" int ds4_gpu_qwen4_live(int on, uint32_t pos, uint32_t rows) {
    using namespace qwen4_cuda;
    live_on = false;
    if (!on) return 1;
    if (!live_cell && !cuda_ok(cudaMalloc(&live_cell, 4), "position")) { live_cell = NULL; return 0; }
    set_live<<<1, 1, 0, cuda_decode_stream()>>>(live_cell, pos);
    if (!cuda_ok(cudaGetLastError(), "position")) return 0;
    live_on = true; live_rows = rows;
    return 1;
}

extern "C" int ds4_gpu_qwen4_attn_prep_tensor(ds4_gpu_tensor *q, ds4_gpu_tensor *gate,
        ds4_gpu_tensor *kc, ds4_gpu_tensor *vc, ds4_gpu_tensor *iqout, ds4_gpu_tensor *ikc,
        const ds4_gpu_tensor *qg, const ds4_gpu_tensor *kp, const ds4_gpu_tensor *vp,
        const ds4_gpu_tensor *iq, const ds4_gpu_tensor *ik, const ds4_gpu_tensor *pos3,
        const void *map, uint64_t size, uint64_t qo, uint64_t ko, uint64_t io,
        uint32_t T, uint32_t H, uint32_t Hkv, uint32_t D, uint32_t nrot,
        uint32_t Hi, uint32_t Di, uint32_t pos0, uint32_t cap, float base, float eps) {
    using namespace qwen4_cuda;
    const uint64_t qb = (uint64_t)T * H * D * 4, kb = (uint64_t)T * Hkv * D * 4, ib = (uint64_t)T * Hi * Di * 4;
    const bool all = q != NULL;                               /* else the keys and the values only: no block for the rest, which is not read */
    if (!T || !H || !Hkv || H % Hkv || !Hi || D < 32 || D > 256 || D % 32 ||
        Di < 32 || Di > 128 || Di % 32 || nrot > 64 || nrot > D || nrot > Di || nrot % 2 ||
        (uint64_t)pos0 + T > cap || !tensor(kp, kb) || !tensor(vp, kb) ||
        (all && (!tensor(q, qb) || !tensor(gate, qb) || !tensor(qg, qb * 2) || !tensor(iq, ib) || !tensor(iqout, ib) ||
                 !tensor(ik, (uint64_t)T * Di * 4) || !tensor(ikc, (uint64_t)(ik_ring ? T + 3 : cap) * Di * 4))) ||
        !tensor(kc, (uint64_t)cap * Hkv * kv_bytes(k_q8, D)) || !tensor(vc, (uint64_t)cap * Hkv * kv_bytes(v_q8, D)) ||
        !tensor(pos3, (uint64_t)cap * 16)) return 0;
    const char *gq = weight(map, size, qo, D * 4), *gk = weight(map, size, ko, D * 4), *giq = weight(map, size, io, Di * 4);
    if (!gq || !gk || !giq) return 0;
    const auto prep = k_q8 ? v_q8 ? attn_prep<true, true> : attn_prep<true, false> : v_q8 ? attn_prep<false, true> : attn_prep<false, false>;
    if (!all) {
        prep<<<dim3(Hkv, T), 32, 0, cuda_decode_stream()>>>(NULL, NULL, (__half *)kc->ptr, (__half *)vc->ptr, NULL, NULL, NULL,
            (const float *)kp->ptr, (const float *)vp->ptr, NULL, NULL, (const uint32_t *)pos3->ptr, (const float *)gq, (const float *)gk,
            (const float *)giq, 0, Hkv, D, Hi, Di, live(), pos0, eps, rope(nrot, base), 1);
        return launched();
    }
    prep<<<dim3(H + Hkv + Hi + 1, T), 32, 0, cuda_decode_stream()>>>((float *)q->ptr,
        (float *)gate->ptr, (__half *)kc->ptr, (__half *)vc->ptr, (float *)iqout->ptr, (float *)ikc->ptr,
        (const float *)qg->ptr, (const float *)kp->ptr, (const float *)vp->ptr, (const float *)iq->ptr,
        (const float *)ik->ptr, (const uint32_t *)pos3->ptr, (const float *)gq, (const float *)gk, (const float *)giq,
        H, Hkv, D, Hi, Di, live(), pos0, eps, rope(nrot, base), ik_rows(ikc, Di));
    return launched();
}

extern "C" int ds4_gpu_qwen4_idx_block_key_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *ik, const ds4_gpu_tensor *pos3, const void *map, uint64_t size,
        uint64_t off, uint32_t b0, uint32_t N, uint32_t ratio, uint32_t D, uint32_t nrot,
        float base, float eps) {
    using namespace qwen4_cuda;
    const uint64_t rows = (uint64_t)b0 + N;
    if (!N || !ratio || D < 32 || D > 128 || D % 32 || nrot > D || nrot > 64 || nrot % 2 ||
        !tensor(out, rows * D * 2) || !tensor(ik, (ik_ring ? N : rows) * ratio * D * 4) || !tensor(pos3, rows * ratio * 16)) return 0;
    const char *w = weight(map, size, off, D * 4);
    if (!w) return 0;
    block_key<<<N, 32, 0, cuda_decode_stream()>>>((__half *)out->ptr, (const float *)ik->ptr,
        (const uint32_t *)pos3->ptr, (const float *)w, live(), b0, live_rows, ratio, D, eps, rope(nrot, base), ik_rows(ik, D));
    return launched();
}

extern "C" int ds4_gpu_qwen4_idx_score_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *tiles,
        const ds4_gpu_tensor *q, const ds4_gpu_tensor *key, uint32_t T, uint32_t N,
        uint32_t H, uint32_t D, uint32_t pos0, uint32_t ratio) {
    using namespace qwen4_cuda;
    const unsigned nt = (N + 7) / 8;
    if (!T || !N || !H || !D || !ratio || !tensor(out, (uint64_t)T * N * 4) ||
        !tensor(q, (uint64_t)T * H * D * 4) || !tensor(key, (uint64_t)N * D * 2) ||
        (tiles && !tensor(tiles, (uint64_t)T * nt * 4))) return 0;
#ifdef __HIP_PLATFORM_AMD__
    if (T >= 32 && !tiles && D == 128 && H <= 4 && !((uintptr_t)key->ptr & 15) && tiles_here() && !g_quality_mode && !getenv("DS4_QWEN4_NO_IDX_MM")) {
        idx_score_tiles<<<dim3(std::max(1u, std::min(16u, N / 512)), (T + 15) / 16), 128, 0, cuda_decode_stream()>>>((float *)out->ptr,
            (const float *)q->ptr, (const __half *)key->ptr, T, N, H, pos0, ratio);
        return launched();
    }
#endif
    if (T >= 32 && !tiles && D == 128 && H <= 4 && !((uintptr_t)key->ptr & 15) && ds4_cuda_attn_tokentile_arch_ok() &&
        !g_quality_mode && !getenv("DS4_QWEN4_NO_IDX_MM")) {
        idx_score_mm<<<dim3(std::max(1u, std::min(16u, N / 512)), (T + 15) / 16), 128, 0, cuda_decode_stream()>>>((float *)out->ptr,
            (const float *)q->ptr, (const __half *)key->ptr, T, N, H, pos0, ratio);
        return launched();
    }
    idx_score<<<dim3((N + 3) / 4, T), 128, 0, cuda_decode_stream()>>>((float *)out->ptr,
        (const float *)q->ptr, (const __half *)key->ptr, N, H, D, pos0, ratio);
    if (!launched()) return 0;
    if (tiles) tile_max<<<dim3((nt + 255) / 256, T), 256, 0, cuda_decode_stream()>>>(
        (unsigned *)tiles->ptr, (const float *)out->ptr, N, nt);
    return launched();
}

extern "C" int ds4_gpu_qwen4_idx_select_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *score,
        const ds4_gpu_tensor *tiles, uint32_t N, uint32_t T, uint32_t K) {
    using namespace qwen4_cuda;
    (void)tiles;
    if (!T || !K || K > N || !tensor(out, (uint64_t)T * K * 4) || !tensor(score, (uint64_t)T * N * 4)) return 0;
    idx_select<<<T, 256, 0, cuda_decode_stream()>>>((int *)out->ptr, (const float *)score->ptr, N, K);
    return launched();
}

extern "C" int ds4_gpu_qwen4_idx_expand_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *count,
        const ds4_gpu_tensor *blocks, uint32_t T, uint32_t K, uint32_t ratio, uint32_t pos0, uint32_t stride) {
    using namespace qwen4_cuda;
    if (!T || !K || !ratio || (uint64_t)K * ratio + ratio - 1 > stride ||
        !tensor(out, (uint64_t)T * stride * 4) || !tensor(count, (uint64_t)T * 4) || !tensor(blocks, (uint64_t)T * K * 4)) return 0;
    idx_expand<<<T, 256, 0, cuda_decode_stream()>>>((int *)out->ptr, (unsigned *)count->ptr,
        (const int *)blocks->ptr, K, ratio, pos0, stride);
    return launched();
}

extern "C" uint64_t ds4_gpu_qwen4_attn_part_floats(uint32_t T, uint32_t H, uint32_t D) {
    return (uint64_t)T * H * 64 * (D + 2);
}

extern "C" int ds4_gpu_qwen4_dense_mm_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, uint64_t off, uint32_t type, uint32_t T, uint32_t K, uint32_t M) {
    using namespace qwen4_cuda;
    if (!T || !K || !M || !tensor(x, (uint64_t)T*K*4) || !tensor(out, (uint64_t)T*M*4)) return 0;
    if (qx_active()) {
        const qx_part part = {off, M, (float *)out->ptr};
        qx_set_stream(cuda_decode_stream());
        const int r = qx_dense(1, &part, (const float *)x->ptr, map, T, K);
        if (r >= 0) return r;
    }
    const uint64_t rb = row_bytes(type,K);
    if (!rb) return 0;
    const char *w = weight(map, size, off, rb*M);
    if (!w) return 0;
    if (T <= 8) return matvec_dispatch((float *)out->ptr, w, (const float *)x->ptr, type, T, K, M);
    /* Two native BF16 products avoid unpacking the full weight matrix. For
     * narrow, long products the extra activation and result traffic dominates. */
    const bool bf16_tiles = (T < 32 || M > 64) && (T < 1024 || (K > 256 && M > 256));
    if (type == 30 && bf16_tiles && T <= INT_MAX && K <= INT_MAX && M <= INT_MAX &&
        g_cublas_ready && !g_quality_mode && ds4_cuda_attn_tokentile_arch_ok() && !getenv("DS4_CUDA_NO_TF32"))
        return dense_bf16_blas((float *)out->ptr, (const float *)x->ptr, w, T, K, M);
    if (type == 1 && T >= 32 && T <= INT_MAX && K <= INT_MAX && M <= INT_MAX &&
        g_cublas_ready && !g_quality_mode && !getenv("DS4_CUDA_NO_TF32"))
        return dense_f16_blas((float *)out->ptr,(const float *)x->ptr,(const __half *)w,T,K,M);
    if (type == 8 && T >= 32 && T <= INT_MAX && K <= INT_MAX && M <= INT_MAX &&
        g_cublas_ready && !g_quality_mode && !getenv("DS4_CUDA_NO_TF32"))
        return dense_q8_blas((float *)out->ptr,(const float *)x->ptr,w,T,K,M);
    if (g_cublas_ready && T >= 32 && K <= INT_MAX && M <= INT_MAX && T <= INT_MAX)
        return dense_blas((float *)out->ptr,(const float *)x->ptr,w,type,T,K,M);
    return matrix_dispatch((float *)out->ptr, (const float *)x->ptr, w, NULL, NULL, NULL,
                           type, 1, T, 1, 1, K, M, 0, false);
}

extern "C" int ds4_gpu_qwen4_dense_mm_prefill_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, uint64_t off, uint32_t type, uint32_t T, uint32_t K, uint32_t M) {
    return ds4_gpu_qwen4_dense_mm_tensor(out, x, map, size, off, type, T, K, M);
}

extern "C" int ds4_gpu_qwen4_matmul_q8_0_tensor(ds4_gpu_tensor *out, const void *map,
        uint64_t size, uint64_t off, uint64_t K, uint64_t M, const ds4_gpu_tensor *x, uint64_t T) {
    if (K > UINT_MAX || M > UINT_MAX || T > UINT_MAX) return 0;
    return ds4_gpu_qwen4_dense_mm_tensor(out, x, map, size, off, 8, T, K, M);
}

extern "C" int ds4_gpu_qwen4_matmul_q8_0_weights_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *w,
        uint32_t K, uint32_t M, const ds4_gpu_tensor *x) {
    using namespace qwen4_cuda;
    const uint64_t rb = row_bytes(8, K);
    if (!K || !M || !rb || !tensor(w, rb*M) || !tensor(x, (uint64_t)K*4) || !tensor(out, (uint64_t)M*4)) return 0;
    return matvec_dispatch((float *)out->ptr, (const char *)w->ptr, (const float *)x->ptr, 8, 1, K, M);
}

extern "C" int ds4_gpu_qwen4_multi_gemv_tensor(const ds4_gpu_tensor *x, uint32_t T,
        uint32_t K, uint32_t N, ds4_gpu_tensor *const *outs, const void *map, uint64_t size,
        const uint64_t *offsets, const uint32_t *types, const uint32_t *rows) {
    if (!N || N > 8 || !outs || !offsets || !types || !rows) return 0;
    if (qx_active()) {
        qx_part part[8];
        bool fit = qwen4_cuda::tensor(x, (uint64_t)T*K*4);
        for (unsigned i = 0; i < N; i++) { part[i] = {offsets[i], rows[i], outs[i] ? (float *)outs[i]->ptr : NULL}; fit = fit && qwen4_cuda::tensor(outs[i], (uint64_t)T*rows[i]*4); }
        if (!fit) return 0;
        qx_set_stream(cuda_decode_stream());
        const int r = qx_dense((int)N, part, (const float *)x->ptr, map, T, K);
        if (r >= 0) return r;
    }
    for (unsigned i = 0; i < N; i++)
        if (!ds4_gpu_qwen4_dense_mm_tensor(outs[i], x, map, size, offsets[i], types[i], T, K, rows[i])) return 0;
    return 1;
}

extern "C" int ds4_gpu_qwen4_q8_pair_tensor(ds4_gpu_tensor *o0, ds4_gpu_tensor *o1,
        const void *map, uint64_t size, uint64_t w0, uint64_t w1, uint64_t K,
        uint64_t M0, uint64_t M1, const ds4_gpu_tensor *x, uint64_t T) {
    if ((M0 & 1) || (M1 & 1)) return 0;
    return ds4_gpu_qwen4_matmul_q8_0_tensor(o0, map, size, w0, K, M0, x, T) &&
           ds4_gpu_qwen4_matmul_q8_0_tensor(o1, map, size, w1, K, M1, x, T);
}

extern "C" int ds4_gpu_qwen4_router_topk_tensor(ds4_gpu_tensor *sel, ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *logits, const ds4_gpu_tensor *x, const void *map, uint64_t size,
        uint64_t off, uint32_t type, uint32_t K, ds4_gpu_tensor *sg, uint32_t T, uint32_t NE, uint32_t NS) {
    using namespace qwen4_cuda;
    if (!T || !NE || NE > 512 || !NS || NS > NE || NS > 32 ||
        !tensor(sel, (uint64_t)T*NS*4) || !tensor(weights, (uint64_t)T*NS*4) || !tensor(logits, (uint64_t)T*NE*4)) return 0;
    const char *wg = K ? weight(map, size, off, row_bytes(type, K)) : NULL;
    if (K && (!wg || !tensor(x, (uint64_t)T*K*4) || !tensor(sg, (uint64_t)T*4))) return 0;
    router<<<T,256,0,cuda_decode_stream()>>>((int *)sel->ptr, (float *)weights->ptr, (const float *)logits->ptr,
        K ? (const float *)x->ptr : NULL, wg, K ? (float *)sg->ptr : NULL, NE, NS, K, type);
    return launched();
}

extern "C" int ds4_gpu_qwen4_moe_mid_tensor(ds4_gpu_tensor *mid, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *sel, const void *map, uint64_t size, uint64_t go, uint64_t uo,
        uint32_t type, uint32_t NE, uint32_t T, uint32_t NS, uint32_t K, uint32_t M,
        uint64_t sgo, uint64_t suo, uint32_t st) {
    using namespace qwen4_cuda;
    const unsigned NO = NS + (st != UINT_MAX);
    if (!T || !NE || !NS || !K || !M || !tensor(mid, (uint64_t)T*NO*M*4) ||
        !tensor(x, (uint64_t)T*K*4) || !tensor(sel, (uint64_t)T*NS*4)) return 0;
    const uint64_t bytes = expert_row_bytes(type, K)*M*NE, sb = row_bytes(st, K)*M;
    const char *g = weight(map,size,go,bytes), *u = weight(map,size,uo,bytes);
    const char *sg = st != UINT_MAX ? weight(map,size,sgo,sb) : NULL;
    const char *su = st != UINT_MAX ? weight(map,size,suo,sb) : NULL;
    if (!g || !u || (st != UINT_MAX && (!sg || !su))) return 0;
    return moe_mv_dispatch((float *)mid->ptr,(const float *)x->ptr,(const int *)sel->ptr,
                           g,u,sg,su,type,st,NE,T,NS,K,M,false);
}

extern "C" int ds4_gpu_qwen4_moe_down_tensor(ds4_gpu_tensor *part, const ds4_gpu_tensor *mid,
        const ds4_gpu_tensor *sel, const void *map, uint64_t size, uint64_t off,
        uint32_t type, uint32_t NE, uint32_t T, uint32_t NS, uint32_t K, uint32_t M,
        uint64_t so, uint32_t st) {
    using namespace qwen4_cuda;
    const unsigned NO = NS + (st != UINT_MAX);
    if (!T || !NE || !NS || !K || !M || !tensor(part,(uint64_t)T*NO*M*4) ||
        !tensor(mid,(uint64_t)T*NO*K*4) || !tensor(sel,(uint64_t)T*NS*4)) return 0;
    const char *w = weight(map,size,off,expert_row_bytes(type,K)*M*NE);
    const char *sw = st != UINT_MAX ? weight(map,size,so,row_bytes(st,K)*M) : NULL;
    if (!w || (st != UINT_MAX && !sw)) return 0;
    return moe_mv_dispatch((float *)part->ptr,(const float *)mid->ptr,(const int *)sel->ptr,
                           w,NULL,sw,NULL,type,st,NE,T,NS,K,M,true);
}

extern "C" int ds4_gpu_qwen4_packed_moe_tensor(ds4_gpu_tensor *part, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *selected, uint32_t layer, uint32_t T) {
    using namespace qwen4_cuda;
    if (!T || !tensor(part, (uint64_t)T*QX_SLOTS*QX_WIDTH*4) || !tensor(x, (uint64_t)T*QX_WIDTH*4) ||
        !tensor(selected, (uint64_t)T*QX_USED*4)) return 0;
    qx_set_stream(cuda_decode_stream());
    return qx_moe((int)layer, (float *)part->ptr, (const float *)x->ptr, (const int *)selected->ptr, T);
}

extern "C" int ds4_gpu_qwen4_packed_share(ds4_gpu_tensor *place) {
    if (!place || !place->ptr) return 0;
    qx_share(place->ptr, ds4_gpu_tensor_bytes(place));
    return 1;
}

/* The same for a token in the predictor. */
extern "C" int ds4_gpu_qwen4_more_moe(ds4_gpu_tensor *part, const ds4_gpu_tensor *x, const ds4_gpu_tensor *selected) {
    using namespace qwen4_cuda;
    if (!tensor(part, (uint64_t)QX_SLOTS*QX_WIDTH*4) || !tensor(x, (uint64_t)QX_WIDTH*4) || !tensor(selected, (uint64_t)QX_USED*4)) return 0;
    qx_set_stream(cuda_decode_stream());
    return qx_more_moe((float *)part->ptr, (const float *)x->ptr, (const int *)selected->ptr);
}
/* A prompt layer by layer: the activations of tokens at .. at + T - 1 of a layer, then the experts for all of them. */
extern "C" int ds4_gpu_qwen4_major_take(ds4_gpu_tensor *near, const ds4_gpu_tensor *x, uint32_t room, uint32_t at, uint32_t T) {
    using namespace qwen4_cuda;
    if (!T || !tensor(near, qx_major_near((int)room)) || !tensor(x, (uint64_t)T*QX_WIDTH*4)) return 0;
    qx_set_stream(cuda_decode_stream());
    return qx_major_take(near->ptr, (int)room, (const float *)x->ptr, (int)at, (int)T);
}
extern "C" int ds4_gpu_qwen4_major_moe(ds4_gpu_tensor *R, ds4_gpu_tensor *sum, const ds4_gpu_tensor *near, uint32_t room,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights, const ds4_gpu_tensor *sg, const ds4_gpu_tensor *inj,
        uint32_t layer, uint32_t T, uint32_t hc, int last) {
    using namespace qwen4_cuda;
    if (!T || T > 65535u || !hc || hc > 4 || !tensor(R, (uint64_t)T*hc*QX_WIDTH*4) || !tensor(sum, (uint64_t)T*QX_WIDTH*8) ||
        !tensor(near, qx_major_near((int)room)) || !tensor(selected, (uint64_t)T*QX_USED*4) || !tensor(weights, (uint64_t)T*QX_USED*4) ||
        !tensor(sg, (uint64_t)T*4) || !tensor(inj, (uint64_t)T*hc*hc*8*4)) return 0;
    qx_set_stream(cuda_decode_stream());
    if (!qx_major((int)layer, (long long *)sum->ptr, near->ptr, (int)room, (const int *)selected->ptr, (const float *)weights->ptr,
                  (const float *)sg->ptr, (int)T, last)) return 0;
    major_combine<<<dim3(QX_WIDTH/256, T), 256, 0, cuda_decode_stream()>>>((float *)R->ptr, (const float *)inj->ptr, (const long long *)sum->ptr, QX_WIDTH, hc);
    return launched();
}

/* The two halves of qx_moe for a cache of experts: the launches a graph can hold, then the choices on the host. */
extern "C" int ds4_gpu_qwen4_packed_moe_front(const ds4_gpu_tensor *x, const ds4_gpu_tensor *selected, uint32_t T) {
    using namespace qwen4_cuda;
    if (!T || !tensor(x, (uint64_t)T*QX_WIDTH*4) || !tensor(selected, (uint64_t)T*QX_USED*4)) return 0;
    qx_set_stream(cuda_decode_stream());
    return qx_moe_front((const float *)x->ptr, (const int *)selected->ptr, T);
}
extern "C" int ds4_gpu_qwen4_packed_moe_back(ds4_gpu_tensor *part, uint32_t layer, uint32_t T) {
    using namespace qwen4_cuda;
    if (!T || !tensor(part, (uint64_t)T*QX_SLOTS*QX_WIDTH*4)) return 0;
    qx_set_stream(cuda_decode_stream());
    return qx_moe_back((int)layer, (float *)part->ptr, T);
}

extern "C" int ds4_gpu_qwen4_moe_reduce_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *part,
        const ds4_gpu_tensor *weights, const ds4_gpu_tensor *sg, const ds4_gpu_tensor *sh,
        ds4_gpu_tensor *R, const ds4_gpu_tensor *inj, uint32_t T, uint32_t NS, uint32_t stride,
        uint32_t D, uint32_t hc) {
    using namespace qwen4_cuda;
    if (!T || !NS || !D || stride < NS + (sg && !sh) || hc > 4 ||
        !tensor(out,(uint64_t)T*D*4) || !tensor(part,(uint64_t)T*stride*D*4) ||
        !tensor(weights,(uint64_t)T*NS*4) || (sg && !tensor(sg,(uint64_t)T*4)) ||
        (sh && !tensor(sh,(uint64_t)T*D*4)) ||
        (hc && (!tensor(R,(uint64_t)T*hc*D*4) || !tensor(inj,(uint64_t)T*hc*hc*8*4)))) return 0;
    moe_reduce<<<dim3((D+255)/256,T),256,0,cuda_decode_stream()>>>((float *)out->ptr,
        hc ? (float *)R->ptr : NULL, hc ? (const float *)inj->ptr : NULL, (const float *)part->ptr,
        (const float *)weights->ptr, sg ? (const float *)sg->ptr : NULL, sh ? (const float *)sh->ptr : NULL,
        NS,stride,D,hc);
    return launched();
}

extern "C" int ds4_gpu_qwen4_moe_build_lists_tensor(ds4_gpu_tensor *lists, ds4_gpu_tensor *counts,
        const ds4_gpu_tensor *sel, uint32_t T, uint32_t NS, uint32_t NE, uint32_t cap) {
    using namespace qwen4_cuda;
    if (!T || !NS || NS > NE || !NE || NE > 512 || cap < T || (uint64_t)T*NS > INT_MAX ||
        !tensor(lists,(uint64_t)NE*cap*4) || !tensor(counts,(uint64_t)NE*4) || !tensor(sel,(uint64_t)T*NS*4)) return 0;
    expert_lists<<<1,256,0,cuda_decode_stream()>>>((int *)lists->ptr,(int *)counts->ptr,(const int *)sel->ptr,T*NS,NE,cap);
    return launched();
}

static int qwen4_moe_mm(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts, const void *map, uint64_t size,
        uint64_t o0, uint64_t o1, uint32_t type, uint32_t NE, uint32_t T, uint32_t NS,
        uint32_t NO, uint32_t K, uint32_t M, uint32_t cap, bool down) {
    using namespace qwen4_cuda;
    if (!T || !NE || !NS || NS > NE || NO < NS || !K || !M || cap < T ||
        !tensor(out,(uint64_t)T*NO*M*4) || !tensor(x,(uint64_t)T*(down ? NO : 1)*K*4) ||
        !tensor(lists,(uint64_t)NE*cap*4) || !tensor(counts,(uint64_t)NE*4)) return 0;
    const uint64_t bytes = expert_row_bytes(type,K)*M*NE;
    const char *w0 = weight(map,size,o0,bytes), *w1 = down ? NULL : weight(map,size,o1,bytes);
    if (!w0 || (!down && !w1)) return 0;
    return matrix_dispatch((float *)out->ptr,(const float *)x->ptr,w0,w1,(const int *)lists->ptr,
        (const int *)counts->ptr,type,NE,T,NS,NO,K,M,cap,down);
}

extern "C" int ds4_gpu_qwen4_moe_mm_mid_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts, const void *map, uint64_t size,
        uint64_t go, uint64_t uo, uint32_t type, uint32_t NE, uint32_t T, uint32_t NS,
        uint32_t NO, uint32_t K, uint32_t M, uint32_t cap) {
    return qwen4_moe_mm(out,x,lists,counts,map,size,go,uo,type,NE,T,NS,NO,K,M,cap,false);
}

extern "C" int ds4_gpu_qwen4_moe_mm_down_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts, const void *map, uint64_t size,
        uint64_t off, uint32_t type, uint32_t NE, uint32_t T, uint32_t NS,
        uint32_t NO, uint32_t K, uint32_t M, uint32_t cap) {
    return qwen4_moe_mm(out,x,lists,counts,map,size,off,0,type,NE,T,NS,NO,K,M,cap,true);
}

extern "C" int ds4_gpu_qwen4_gdn_front_tensor(ds4_gpu_tensor *qkv, ds4_gpu_tensor *state,
        const ds4_gpu_tensor *mixed, ds4_gpu_tensor *ga, ds4_gpu_tensor *gb,
        const void *map, uint64_t size, uint64_t co, uint64_t ao, uint64_t bo, uint64_t so, uint64_t dto,
        uint32_t type, uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t D, uint32_t CK, uint32_t K,
        ds4_gpu_tensor *snap, uint32_t st, ds4_gpu_tensor *snap2, uint32_t st2) {
    using namespace qwen4_cuda;
    const uint64_t C = ((uint64_t)2*Hk+Hv)*D, hb = (CK-1)*C*4;
    if (!T || !Hk || !Hv || !D || !K || C > UINT_MAX || CK < 2 || CK > 4 ||
        !tensor(qkv,(uint64_t)T*C*4) || !tensor(state,hb) ||
        (snap && (st >= T || !tensor(snap,hb))) || (snap2 && (st2 >= T || !tensor(snap2,hb)))) return 0;
    const char *w = weight(map,size,co,C*CK*4);
    if (!w || !ds4_gpu_qwen4_dense_mm_tensor(ga,mixed,map,size,ao,type,T,K,Hv) ||
              !ds4_gpu_qwen4_dense_mm_tensor(gb,mixed,map,size,bo,type,T,K,Hv)) return 0;
    return launch_conv((float *)qkv->ptr,(float *)state->ptr,(const float *)w,
        T,C,CK,true,snap ? (float *)snap->ptr : NULL,st,snap2 ? (float *)snap2->ptr : NULL,st2) &&
        ds4_gpu_qwen4_gdn_prep_tensor(qkv,ga,gb,map,size,so,dto,T,Hk,Hv,D);
}

/* A recurrent layer of a block to verify: the state goes from `from` to `state`, the inputs stay for a rewind.
 * from = state and no raw: plain decoding, the same kernels.  type UINT32_MAX: ga and gb are there already. */
extern "C" int ds4_gpu_qwen4_gdn_verify_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *from, ds4_gpu_tensor *state,
        ds4_gpu_tensor *qkv, ds4_gpu_tensor *raw, ds4_gpu_tensor *hist, const ds4_gpu_tensor *mixed, ds4_gpu_tensor *ga, ds4_gpu_tensor *gb,
        const void *map, uint64_t size, uint64_t co, uint64_t ao, uint64_t bo, uint64_t so, uint64_t dto,
        uint32_t type, uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t D, uint32_t CK, uint32_t K) {
    using namespace qwen4_cuda;
    const uint64_t C = ((uint64_t)2*Hk+Hv)*D, bytes = (uint64_t)Hv*D*D*4;
    if (!T || T > 8 || D != 128 || CK != 4 || !tensor(qkv,(uint64_t)T*C*4) || (raw && !tensor(raw,(uint64_t)T*C*4)) || !tensor(hist,3*C*4) ||
        !tensor(from,bytes) || !tensor(state,bytes) || !tensor(out,(uint64_t)T*Hv*D*4)) return 0;
    const char *w = weight(map,size,co,C*CK*4);
    if (!w || (type != UINT_MAX && (!ds4_gpu_qwen4_dense_mm_tensor(ga,mixed,map,size,ao,type,T,K,Hv) ||
              !ds4_gpu_qwen4_dense_mm_tensor(gb,mixed,map,size,bo,type,T,K,Hv))) ||
        !launch_conv((float *)qkv->ptr,(float *)hist->ptr,(const float *)w,T,C,CK,true,NULL,0,NULL,0,raw ? (float *)raw->ptr : NULL) ||
        !ds4_gpu_qwen4_gdn_prep_tensor(qkv,ga,gb,map,size,so,dto,T,Hk,Hv,D)) return 0;
    gdn_scan<1,128><<<dim3(32,Hv),128,0,cuda_decode_stream()>>>((float *)out->ptr,(const float *)from->ptr,(float *)state->ptr,
        (const float *)qkv->ptr,(const float *)ga->ptr,(const float *)gb->ptr,T,Hk,Hv,NULL,0,NULL,0);
    return launched();
}
/* rows > 0: states and histories after the first `rows` tokens of the block.  0: only copies hist_from to hist. */
extern "C" int ds4_gpu_qwen4_rewind(const ds4_gpu_qwen4_rewind_args *r, uint32_t rows) {
    using namespace qwen4_cuda;
    const uint64_t C = ((uint64_t)2*r->Hk+r->Hv)*r->D;
    if (r->n > 48 || r->D != 128 || r->H > 9) return 0;
    rewind_layers l = {};
#define PTR(x) (x ? (float *)x->ptr : NULL)
    for (uint32_t i = 0; i < r->n; i++) {
        l.from[i] = PTR(r->from[i]); l.state[i] = PTR(r->state[i]); l.qkv[i] = PTR(r->qkv[i]); l.a[i] = PTR(r->a[i]); l.b[i] = PTR(r->b[i]);
        l.hist_from[i] = PTR(r->hist_from[i]); l.hist[i] = PTR(r->hist[i]); l.raw[i] = PTR(r->raw[i]);
        if (!l.hist_from[i] || !l.hist[i] || (rows && (!l.from[i] || !l.state[i] || !l.qkv[i] || !l.a[i] || !l.b[i] || !l.raw[i]))) return 0;
    }
    if (rows) gdn_rewind<128><<<dim3(32,r->Hv,r->n),128,0,cuda_decode_stream()>>>(l,rows,r->Hk,r->Hv);
    roll_history<<<dim3((C+255)/256,r->n),256,0,cuda_decode_stream()>>>(l,rows,3,C);
    rewind_layers p = {};
    p.hist_from[0] = PTR(r->ple_from); p.hist[0] = PTR(r->ple_to); p.raw[0] = PTR(r->ple_raw);
#undef PTR
    if (!p.hist_from[0] || !p.hist[0] || (rows && !p.raw[0])) return 0;
    roll_history<<<dim3((r->ple_width+255)/256,1),256,0,cuda_decode_stream()>>>(p,rows,r->H,r->ple_width);
    return launched();
}
extern "C" int ds4_gpu_qwen4_draft_tap(void *context, int tap, const ds4_gpu_tensor *x, uint32_t pos, uint32_t T) {
    if (!qwen4_cuda::tensor(x,(uint64_t)T*QD_WIDTH*4)) return 0;
    qd_set_stream(cuda_decode_stream());
    return qd_tap((qd_context *)context,tap,(const float *)x->ptr,pos,T);
}
extern "C" int ds4_gpu_qwen4_draft_tap_part(void *context, int tap, const ds4_gpu_tensor *x, uint32_t pos, uint32_t T, uint32_t at, uint32_t n) {
    if (!n || at + n > T || !qwen4_cuda::tensor(x,(uint64_t)n*QD_WIDTH*4)) return 0;
    qd_set_stream(cuda_decode_stream());
    return qd_tap_part((qd_context *)context,tap,(const float *)x->ptr,pos,T,at,n);
}
/* After a pass of at most 8 tokens: the taps it copied are those of positions pos .. pos + T - 1. */
extern "C" int ds4_gpu_qwen4_draft_taken(void *context, uint32_t pos, uint32_t T) {
    qd_set_stream(cuda_decode_stream());
    return qd_taken((qd_context *)context,pos,T);
}
struct qwen4_draft_head { const void *map; uint64_t offset; };
static int qwen4_draft_logits(void *arg, const float *x, float *logits, void *stream) {
    const qwen4_draft_head *h = (const qwen4_draft_head *)arg;
    const qx_part p = {h->offset,qd_vocab(),logits};
    qx_set_stream(stream);
    return qx_dense(1,&p,x,h->map,7,QD_WIDTH) == 1;
}
/* The 7 proposals after `anchor`.  logits: scratch for 7 rows.  mask: a bit for each token under the penalty. */
extern "C" int ds4_gpu_qwen4_draft(void *context, const float *anchor_row, int anchor, ds4_gpu_tensor *logits,
        const void *map, uint64_t head, const uint32_t *mask, float penalty, int *token, float *prob) {
    if (!qwen4_cuda::tensor(logits,(uint64_t)7*qd_vocab()*4) || (penalty != 0.0f && !mask)) return 0;
    qd_set_stream(cuda_decode_stream());
    if (penalty != 0.0f && !qd_seen(mask)) return 0;
    qwen4_draft_head h = {map,head};
    const int ok = qd_propose((qd_context *)context,anchor_row,anchor,penalty,(float *)logits->ptr,qwen4_draft_logits,&h,head,token,prob);
    qx_set_stream(cuda_decode_stream());
    return ok;
}
/* The k best of each row.  penalty: taken off the tokens of the mask given last, and off seen[0 .. r] in row r. */
extern "C" int ds4_gpu_qwen4_top(const ds4_gpu_tensor *logits, uint32_t rows, int k, const int *seen, float penalty, int *token, float *value) {
    if (!qwen4_cuda::tensor(logits,(uint64_t)rows*QD_VOCAB*4)) return 0;
    qd_set_stream(cuda_decode_stream());
    return qd_top((const float *)logits->ptr,rows,k,seen,penalty,token,value);
}
/* The same without the wait: mask (NULL: as it was) and the search launched after the pass, taken with qd_top_take once the card is done. */
extern "C" int ds4_gpu_qwen4_top_start(const ds4_gpu_tensor *logits, uint32_t rows, int k, const uint32_t *mask, const int *seen, float penalty) {
    if (!qwen4_cuda::tensor(logits,(uint64_t)rows*QD_VOCAB*4)) return 0;
    qd_set_stream(cuda_decode_stream());
    return (!mask || qd_seen(mask)) && qd_top_start((const float *)logits->ptr,rows,k,seen,penalty);
}
/* A row of logits kept apart, on the card. */
extern "C" int ds4_gpu_qwen4_logits_hold(ds4_gpu_tensor *to, const ds4_gpu_tensor *logits, uint32_t row) {
    const uint64_t n = (uint64_t)QD_VOCAB*4;
    if (!qwen4_cuda::tensor(to,n) || !qwen4_cuda::tensor(logits,(row+1)*n)) return 0;
    return cuda_ok(cudaMemcpyAsync(to->ptr,(const char *)logits->ptr+row*n,n,cudaMemcpyDeviceToDevice,cuda_decode_stream()),"Qwen logits kept");
}
extern "C" int ds4_gpu_qwen4_logits_row(const ds4_gpu_tensor *logits, uint32_t row, float *to) {
    if (!qwen4_cuda::tensor(logits,(uint64_t)(row+1)*QD_VOCAB*4)) return 0;
    qd_set_stream(cuda_decode_stream());
    return qd_row((const float *)logits->ptr+(uint64_t)row*QD_VOCAB,to,QD_VOCAB);
}

extern "C" int ds4_gpu_qwen4_decode_fusions_enabled(void) { return 1; }

extern "C" int ds4_gpu_qwen4_hc_combine_norm_tensor(ds4_gpu_tensor *next, const ds4_gpu_tensor *blk,
        const ds4_gpu_tensor *oldinj, ds4_gpu_tensor *xn, ds4_gpu_tensor *inj, const ds4_gpu_tensor *R,
        const void *map, uint64_t size, uint64_t go, uint64_t io, uint32_t type,
        uint32_t T, uint32_t E, uint32_t hc, uint32_t ni, float eps) {
    const uint64_t bytes = (uint64_t)T*E*hc*4;
    if (!qwen4_cuda::tensor(next,bytes) || !qwen4_cuda::tensor(R,bytes) || next->ptr == R->ptr ||
        !inj || !oldinj || inj->ptr == oldinj->ptr) return 0;
    if (!cuda_ok(cudaMemcpyAsync(next->ptr,R->ptr,bytes,cudaMemcpyDeviceToDevice,cuda_decode_stream()),"Qwen HC copy")) return 0;
    return ds4_gpu_qwen4_hc_combine_tensor(next,blk,oldinj,T,E,hc) &&
           ds4_gpu_qwen4_hc_norm_tensor(xn,inj,next,map,size,go,io,type,T,E,hc,ni,eps);
}

extern "C" int ds4_gpu_qwen4_mtp_stage_tensor(ds4_gpu_tensor *cat, const ds4_gpu_tensor *e,
        const ds4_gpu_tensor *R, const void *map, uint64_t size, uint64_t eo, uint64_t ho,
        uint32_t E, uint32_t hc, float eps) {
    using namespace qwen4_cuda;
    if (!E || !hc || hc > 4 || !tensor(cat,(uint64_t)(hc+1)*2*E*4) ||
        !tensor(e,(uint64_t)E*4) || !tensor(R,(uint64_t)hc*E*4)) return 0;
    const char *ge = weight(map,size,eo,(uint64_t)E*4), *gh = weight(map,size,ho,(uint64_t)hc*E*4);
    if (!ge || !gh) return 0;
    mtp_stage<<<hc+1,256,0,cuda_decode_stream()>>>((float *)cat->ptr,(const float *)e->ptr,
        (const float *)R->ptr,(const float *)ge,(const float *)gh,E,hc,eps);
    return launched();
}

extern "C" int ds4_gpu_qwen4_mtp_combine_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *proj,
        uint32_t E, uint32_t hc) {
    using namespace qwen4_cuda;
    if (!E || !hc || hc > 4 || !tensor(out,(uint64_t)hc*E*4) || !tensor(proj,(uint64_t)(hc+1)*E*4)) return 0;
    mtp_combine<<<((uint64_t)E*hc+255)/256,256,0,cuda_decode_stream()>>>((float *)out->ptr,(const float *)proj->ptr,E,hc);
    return launched();
}

extern "C" int ds4_gpu_qwen4_argmax_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *scratch,
        const ds4_gpu_tensor *logits, uint32_t N) {
    using namespace qwen4_cuda;
    const uint64_t blocks = ((uint64_t)N+4095)/4096;
    if (!N || !tensor(out,4) || !tensor(logits,(uint64_t)N*4) || !tensor(scratch,blocks*sizeof(max_pair))) return 0;
    argmax<false><<<blocks,256,0,cuda_decode_stream()>>>((int *)out->ptr,(max_pair *)scratch->ptr,(const float *)logits->ptr,N);
    argmax<true><<<1,256,0,cuda_decode_stream()>>>((int *)out->ptr,(max_pair *)scratch->ptr,NULL,blocks);
    return launched();
}

extern "C" int ds4_gpu_qwen4_vision_encode(float *out, const float *patches, const float *pos_embed,
        uint32_t N, uint32_t grid_w, const void *map, uint64_t size, const ds4_qwen4_vision_weights *w) {
    using namespace qwen4_cuda;
    if (!out || !patches || !pos_embed || !w || !map || !N || N > 65535 || ds4_gpu_commands_active()) return 0;
    const unsigned E = w->n_embd, FF = w->n_ff, H = w->n_head, D = H ? E/H : 0;
    const unsigned P = w->n_patch, M = w->n_merge, O = w->n_out;
    if (M != 2 || !grid_w || grid_w%M || N%grid_w || (N/grid_w)%M ||
        (D != 64 && D != 72) || H*D != E || !FF || !O || !P || P > 32 || E%32) return 0;
    const unsigned IP = 3*P*P, ME = E*M*M, merged = N/(M*M);
    std::vector<ds4_gpu_tensor *> buffers;
    auto alloc = [&](uint64_t n) {
        ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(n*4);
        buffers.push_back(t);
        return t;
    };
    ds4_gpu_tensor *patch = alloc((uint64_t)N*IP), *a0 = alloc((uint64_t)N*E), *a1 = alloc((uint64_t)N*E);
    ds4_gpu_tensor *pos = alloc((uint64_t)N*E), *x = alloc((uint64_t)N*E), *tmp = alloc((uint64_t)N*E);
    ds4_gpu_tensor *qkv = alloc((uint64_t)N*3*E), *q = alloc((uint64_t)N*E), *k = alloc((uint64_t)N*E);
    ds4_gpu_tensor *v = alloc((uint64_t)N*E), *attn = alloc((uint64_t)N*E), *ffn = alloc((uint64_t)N*FF);
    ds4_gpu_tensor *m0 = alloc((uint64_t)merged*ME), *res = alloc((uint64_t)merged*O);
    bool ok = true, active = false;
    for (const auto b : buffers) if (!b) ok = false;
    auto ptr = [](ds4_gpu_tensor *t) { return (float *)t->ptr; };
    auto wf = [&](uint64_t off, unsigned n) { return (const float *)weight(map,size,off,(uint64_t)n*4); };
    auto mm = [&](ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t off, unsigned type,
                  unsigned rows, unsigned K, unsigned M) {
        return ds4_gpu_qwen4_dense_mm_tensor(dst,src,map,size,off,type,rows,K,M);
    };
    auto norm = [&](ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t wo, uint64_t bo) {
        const float *wgt = wf(wo,E), *bias = wf(bo,E);
        if (!wgt || !bias) return 0;
        vis_norm<<<N,256,0,cuda_decode_stream()>>>(ptr(dst),(const float *)src->ptr,wgt,bias,E,w->eps);
        return launched();
    };
    auto add = [&](ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t bo, unsigned rows,
                   unsigned width, unsigned mode) {
        const float *bias = wf(bo,width);
        if (!bias) return 0;
        vis_add<<<((uint64_t)rows*width+255)/256,256,0,cuda_decode_stream()>>>(ptr(dst),
            src ? (const float *)src->ptr : NULL,bias,rows,width,mode);
        return launched();
    };
    do {
        if (!ok) break;
        ok = ds4_gpu_tensor_write(patch,0,patches,(uint64_t)N*IP*4) &&
             ds4_gpu_tensor_write(pos,0,pos_embed,(uint64_t)N*E*4);
        if (!ok || !(active = ds4_gpu_begin_commands())) { ok = false; break; }
        ok = mm(a0,patch,w->patch_w0,w->patch_type,N,IP,E) && mm(a1,patch,w->patch_w1,w->patch_type,N,IP,E);
        const float *pb = wf(w->patch_b,E);
        if (!ok || !pb) { ok = false; break; }
        vis_patch<<<((uint64_t)N*E+255)/256,256,0,cuda_decode_stream()>>>(ptr(x),ptr(a0),ptr(a1),pb,ptr(pos),N,E);
        ok = launched();
        for (unsigned l = 0; ok && l < DS4_QWEN4_VISION_LAYERS; l++) {
            const auto &lw = w->layer[l];
            ok = norm(tmp,x,lw.ln1_w,lw.ln1_b) && mm(qkv,tmp,lw.qkv_w,lw.qkv_type,N,E,3*E);
            const float *qb = wf(lw.qkv_b,3*E);
            if (!ok || !qb) { ok = false; break; }
            vis_qkv<<<N,256,0,cuda_decode_stream()>>>(ptr(q),ptr(k),ptr(v),ptr(qkv),qb,H,D,grid_w);
            vis_attention<<<dim3(N,H),32,0,cuda_decode_stream()>>>(ptr(attn),ptr(q),ptr(k),ptr(v),N,H,D);
            ok = launched() && mm(tmp,attn,lw.out_w,lw.out_type,N,E,E) && add(x,tmp,lw.out_b,N,E,2) &&
                 norm(tmp,x,lw.ln2_w,lw.ln2_b) && mm(ffn,tmp,lw.up_w,lw.up_type,N,E,FF) &&
                 add(ffn,NULL,lw.up_b,N,FF,0) && mm(tmp,ffn,lw.down_w,lw.down_type,N,FF,E) &&
                 add(x,tmp,lw.down_b,N,E,2);
        }
        ok = ok && norm(tmp,x,w->post_ln_w,w->post_ln_b) && mm(m0,tmp,w->mm0_w,w->mm0_type,merged,ME,ME) &&
             add(m0,NULL,w->mm0_b,merged,ME,1) && mm(res,m0,w->mm2_w,w->mm2_type,merged,ME,O) &&
             add(res,NULL,w->mm2_b,merged,O,2);
    } while (false);
    if (active && !ds4_gpu_end_commands()) ok = false;
    if (ok) ok = ds4_gpu_tensor_read(res,0,out,(uint64_t)merged*O*4);
    for (auto it = buffers.rbegin(); it != buffers.rend(); ++it) ds4_gpu_tensor_free(*it);
    return ok;
}

/* The same encoder with nothing of it kept on the card: each matrix comes from the file when it is needed, by parts, into a workspace
 * of 8 rows of n_embd a patch and two stages.  `work`: a region of the card free for that time, NULL: allocated here and given back. */
static const uint64_t VIS_STAGE = (uint64_t)16 << 20, VIS_VECTORS = (uint64_t)128 << 10;
extern "C" uint64_t ds4_gpu_qwen4_vision_work(uint32_t N, const ds4_qwen4_vision_weights *w) {
    using namespace qwen4_cuda;
    return w ? (uint64_t)N*w->n_embd*8*4 + 2*VIS_STAGE + VIS_VECTORS + 256 : 0;
}
extern "C" int ds4_gpu_qwen4_vision_stream(float *out, const float *patches, const float *pos_embed,
        uint32_t N, uint32_t grid_w, const void *map, uint64_t size, const ds4_qwen4_vision_weights *w,
        void *work, uint64_t work_bytes) {
    using namespace qwen4_cuda;
    if (!out || !patches || !pos_embed || !w || !map || !N || N > 65535 || ds4_gpu_commands_active()) return 0;
    const unsigned E = w->n_embd, FF = w->n_ff, H = w->n_head, D = H ? E/H : 0;
    const unsigned P = w->n_patch, M = w->n_merge, O = w->n_out;
    if (M != 2 || !grid_w || grid_w%M || N%grid_w || (N/grid_w)%M ||
        (D != 64 && D != 72) || H*D != E || !FF || !O || !P || P > 32 || E%32) return 0;
    const unsigned IP = 3*P*P, ME = E*M*M, merged = N/(M*M);
    const uint64_t need = ds4_gpu_qwen4_vision_work(N,w), unit = (uint64_t)N*E;
    if (IP > E || FF > 6*E || O > ME || (uint64_t)std::max(std::max(3*E,ME),FF)*4 > VIS_VECTORS/4) {
        fprintf(stderr, "ds4: Qwen4 vision: an encoder of another shape (%u, %u, %u)\n", E, FF, O);
        return 0;
    }
    void *own = NULL;
    if (!work) {
        if (cudaMalloc(&own,need) != cudaSuccess) {
            (void)cudaGetLastError();
            fprintf(stderr, "ds4: Qwen4 vision: %.0f MiB of the card needed for the time of an image\n", (double)need/1048576.0);
            return 0;
        }
        work = own;
        work_bytes = need;
    }
    if (!cuda_ok(cudaDeviceSynchronize(),"Qwen4 vision start") || work_bytes < need) { if (own) (void)cudaFree(own); return 0; }
    float *const x = (float *)(((uintptr_t)work + 255) & ~(uintptr_t)255);
    float *const tmp = x + unit, *const z = tmp + unit;      /* z: 6 units, for what lives between two of the lines below */
    char *const raw = (char *)(z + 6*unit), *const wide = raw + VIS_STAGE, *const vectors = wide + VIS_STAGE;
    unsigned turn = 0;
    cudaStream_t stream = cuda_decode_stream();
    /* The stream runs in order: a place is written again only behind the kernels that read it. */
    auto up = [&](void *dst, uint64_t off, uint64_t bytes) {
        return off <= size && bytes <= size - off &&
               cuda_ok(cudaMemcpyAsync(dst,(const char *)map+off,bytes,cudaMemcpyHostToDevice,stream),"Qwen4 vision weights");
    };
    auto vec = [&](uint64_t off, unsigned n) -> const float * {
        float *const dst = (float *)(vectors + (turn++ % 4)*(VIS_VECTORS/4));
        return up(dst,off,(uint64_t)n*4) ? dst : NULL;
    };
    auto mm = [&](float *dst, const float *src, uint64_t off, unsigned type, unsigned rows, unsigned K, unsigned cols) {
        const uint64_t rb = row_bytes(type,K), widest = std::max(rb,(uint64_t)K*4);
        const unsigned tile = rb ? (unsigned)std::min((uint64_t)cols,VIS_STAGE/widest) : 0;
        const float alpha = 1, beta = 0;
        if (!tile) return 0;
        for (unsigned r = 0; r < cols; r += tile) {
            const unsigned n = std::min(tile,cols-r);
            if (!up(type ? raw : wide,off + (uint64_t)r*rb,(uint64_t)n*rb)) return 0;
#define QWEN_UNPACK(TYPE) case TYPE: unpack<TYPE><<<((uint64_t)n*K+255)/256,256,0,stream>>>((float *)wide,raw,K,n,rb); break
            switch (type) {
            case 0: break;
            QWEN_UNPACK(1); QWEN_UNPACK(8); QWEN_UNPACK(30);
            default: return 0;
            }
#undef QWEN_UNPACK
            if (!launched() || !cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0),CUBLAS_OP_T,CUBLAS_OP_N,
                    n,rows,K,&alpha,wide,CUDA_R_32F,K,src,CUDA_R_32F,K,&beta,dst+r,CUDA_R_32F,cols,
                    CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT),"Qwen4 vision projection")) return 0;
        }
        return 1;
    };
    auto norm = [&](float *dst, const float *src, uint64_t wo, uint64_t bo) {
        const float *wgt = vec(wo,E), *bias = vec(bo,E);
        if (!wgt || !bias) return 0;
        vis_norm<<<N,256,0,stream>>>(dst,src,wgt,bias,E,w->eps);
        return launched();
    };
    auto add = [&](float *dst, const float *src, uint64_t bo, unsigned rows, unsigned width, unsigned mode) {
        const float *bias = vec(bo,width);
        if (!bias) return 0;
        vis_add<<<((uint64_t)rows*width+255)/256,256,0,stream>>>(dst,src,bias,rows,width,mode);
        return launched();
    };
    bool ok = false;
    do {
        float *const a0 = z + unit, *const a1 = a0 + unit, *const pos = a1 + unit;
        if (!cuda_ok(cudaMemcpyAsync(z,patches,(uint64_t)N*IP*4,cudaMemcpyHostToDevice,stream),"Qwen4 vision patches") ||
            !cuda_ok(cudaMemcpyAsync(pos,pos_embed,unit*4,cudaMemcpyHostToDevice,stream),"Qwen4 vision positions") ||
            !mm(a0,z,w->patch_w0,w->patch_type,N,IP,E) || !mm(a1,z,w->patch_w1,w->patch_type,N,IP,E)) break;
        const float *pb = vec(w->patch_b,E);
        if (!pb) break;
        vis_patch<<<(unit+255)/256,256,0,stream>>>(x,a0,a1,pb,pos,N,E);
        ok = launched();
        for (unsigned l = 0; ok && l < DS4_QWEN4_VISION_LAYERS; l++) {
            const auto &lw = w->layer[l];
            float *const q = z + 3*unit, *const k = q + unit, *const v = k + unit;
            const float *qb = NULL;
            ok = norm(tmp,x,lw.ln1_w,lw.ln1_b) && mm(z,tmp,lw.qkv_w,lw.qkv_type,N,E,3*E) && (qb = vec(lw.qkv_b,3*E));
            if (!ok) break;
            vis_qkv<<<N,256,0,stream>>>(q,k,v,z,qb,H,D,grid_w);
            vis_attention<<<dim3(N,H),32,0,stream>>>(z,q,k,v,N,H,D);
            ok = launched() && mm(tmp,z,lw.out_w,lw.out_type,N,E,E) && add(x,tmp,lw.out_b,N,E,2) &&
                 norm(tmp,x,lw.ln2_w,lw.ln2_b) && mm(z,tmp,lw.up_w,lw.up_type,N,E,FF) &&
                 add(z,NULL,lw.up_b,N,FF,0) && mm(tmp,z,lw.down_w,lw.down_type,N,FF,E) &&
                 add(x,tmp,lw.down_b,N,E,2);
        }
        float *const res = z + unit;
        ok = ok && norm(tmp,x,w->post_ln_w,w->post_ln_b) && mm(z,tmp,w->mm0_w,w->mm0_type,merged,ME,ME) &&
             add(z,NULL,w->mm0_b,merged,ME,1) && mm(res,z,w->mm2_w,w->mm2_type,merged,ME,O) &&
             add(res,NULL,w->mm2_b,merged,O,2) &&
             cuda_ok(cudaMemcpyAsync(out,res,(uint64_t)merged*O*4,cudaMemcpyDeviceToHost,stream),"Qwen4 vision result");
    } while (false);
    ok = cuda_ok(cudaDeviceSynchronize(),"Qwen4 vision end") && ok;      /* nothing of it runs any more when the region goes back */
    if (own) ok = cuda_ok(cudaFree(own),"Qwen4 vision free") && ok;
    return ok;
}

extern "C" int ds4_gpu_qwen4_attn_decode_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *gate, const ds4_gpu_tensor *kc, const ds4_gpu_tensor *vc,
        const ds4_gpu_tensor *sel, const ds4_gpu_tensor *count, ds4_gpu_tensor *partial,
        uint32_t T, uint32_t H, uint32_t Hkv, uint32_t D, uint32_t pos0, bool sparse, uint32_t stride, float scale) {
    using namespace qwen4_cuda;
    const uint64_t n = (uint64_t)T * H * D * 4, rows = ((uint64_t)pos0 + T) * Hkv;
    if (!T || !H || !Hkv || H % Hkv || (D != 32 && D != 128 && D != 256) ||
        !tensor(out, n) || !tensor(q, n) || !tensor(gate, n) || !tensor(kc, rows * kv_bytes(k_q8, D)) || !tensor(vc, rows * kv_bytes(v_q8, D)) ||
        (sparse && (!stride || !tensor(sel, (uint64_t)T * stride * 4) || !tensor(count, (uint64_t)T * 4)))) return 0;
    const unsigned keys = sparse ? stride : pos0 + T;
    const char *const ahead = getenv("DS4_QWEN4_ATTN_AHEAD");           /* 0: attention_group, 1: attention_ahead, the same bits; 2 (default): two tokens at a time; 3: and no low halves */
    const int how = ahead && *ahead ? atoi(ahead) : 2;
    const bool pairs = how >= 2 && k_q8 && v_q8 && H / Hkv <= 8;
#ifdef __HIP_PLATFORM_AMD__
    if (!partial && T > 1 && pairs && D == 256 && tiles_here() && !((uintptr_t)kc->ptr&15) && !((uintptr_t)vc->ptr&15) && !g_quality_mode && !getenv("DS4_QWEN4_NO_ATTN_MM")) {
        const int done = attention_pairs(how == 2,(float *)out->ptr,(const float *)q->ptr,(const float *)gate->ptr,(const __half *)kc->ptr,(const __half *)vc->ptr,
            sparse ? (const int *)sel->ptr : NULL,sparse ? (const unsigned *)count->ptr : NULL,T,H,Hkv,pos0,stride,sparse,scale);
        if (done) return done > 0;
    }
#endif
    if (!partial && (T >= 32 || (T > 1 && pairs)) && D == 256 && H/Hkv <= 16 &&
        !((uintptr_t)kc->ptr&15) && !((uintptr_t)vc->ptr&15) &&
        ds4_cuda_attn_tokentile_arch_ok() && !g_quality_mode && !getenv("DS4_QWEN4_NO_ATTN_MM")) {
        if (pairs) {
            const int done = attention_pairs(how == 2,(float *)out->ptr,(const float *)q->ptr,(const float *)gate->ptr,
                (const __half *)kc->ptr,(const __half *)vc->ptr,sparse ? (const int *)sel->ptr : NULL,
                sparse ? (const unsigned *)count->ptr : NULL,T,H,Hkv,pos0,stride,sparse,scale);
            if (done) return done > 0;
        }
        const auto group = k_q8 && v_q8 && how ? attention_ahead : k_q8 ? v_q8 ? attention_group<true, true> : attention_group<true, false> :
                                  v_q8 ? attention_group<false, true> : attention_group<false, false>;
        group<<<dim3(Hkv,T),256,0,cuda_decode_stream()>>>((float *)out->ptr,
            (const float *)q->ptr,(const float *)gate->ptr,(const __half *)kc->ptr,(const __half *)vc->ptr,
            sparse ? (const int *)sel->ptr : NULL,sparse ? (const unsigned *)count->ptr : NULL,
            H,Hkv,pos0,stride,sparse,scale);
        return launched();
    }
    /* packed: 16 keys a split or a 64th of them, each token by itself: the bits do not depend on the block it is in */
    const unsigned least = qx_active() ? 16 : 32, splits = partial ? live() ? 64 : std::min(64u, (keys + least - 1) / least) : 1;
    const unsigned per = qx_active() && partial ? 0 : (keys + splits - 1) / splits;
    if (partial && !tensor(partial, (uint64_t)T * H * splits * (D + 2) * 4)) return 0;
    const dim3 grid((H + 3) / 4, T, splits);
#define QWEN_ATTN(DIM) (k_q8 ? v_q8 ? attention<DIM, true, true> : attention<DIM, true, false> : \
        v_q8 ? attention<DIM, false, true> : attention<DIM, false, false>)<<<grid, 128, 0, cuda_decode_stream()>>>((float *)out->ptr, \
        partial ? (float *)partial->ptr : NULL, (const float *)q->ptr, (const float *)gate->ptr, \
        (const __half *)kc->ptr, (const __half *)vc->ptr, sparse ? (const int *)sel->ptr : NULL, \
        sparse ? (const unsigned *)count->ptr : NULL, H, Hkv, live(), pos0, stride, sparse, splits, per, scale)
    if (D == 32) { QWEN_ATTN(32); }
    else if (D == 128) { QWEN_ATTN(128); }
    else { QWEN_ATTN(256); }
#undef QWEN_ATTN
    if (!launched()) return 0;
    if (splits > 1) attn_merge<<<dim3(H, T), D, 0, cuda_decode_stream()>>>((float *)out->ptr,
        (const float *)partial->ptr, (const float *)gate->ptr, H, D, splits);
    return launched();
}
