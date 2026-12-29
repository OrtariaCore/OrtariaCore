// GDP memory over a prompt: the recurrence of gdp_scan_warp_kernel, a chain of T*(nh + 1) steps for each value column.
//
// That kernel gave a warp to each column: every step read its key from the card's memory again, 6 GB for a layer and 2 048
// tokens, and added its 32 parts with 5 exchanges between lanes.  Here a block reads GDP_G tokens once for its 16 columns,
// with the norms and gates they all need, and 8 lanes share a column: each adds 4 of the 32 parts itself, in the order of the
// same tree, so 3 exchanges are left and one warp follows 4 columns.  Same operations in the same order, so the same bits.
// Included inside namespace m5_gpu.
#pragma once

#define GDP_G 8                                            /* tokens read together */

template <uint32_t NH> __global__ void __launch_bounds__(128, 2) gdp_scan_kept_kernel(
        float *__restrict__ o_out, float *__restrict__ S_buf,
        const float *__restrict__ q, const float *__restrict__ k, const float *__restrict__ v,
        const float *__restrict__ dec_raw, const float *__restrict__ beta_raw,
        const float *__restrict__ a_log, const float *__restrict__ dt_bias,
        uint32_t T, uint32_t qk_heads, uint32_t v_heads, uint32_t v_d, float decay_lb) {
    __shared__ __align__(16) float4 X[GDP_G * 4][32];      /* [token*4 + step][part]: the keys, then the query as step 3 */
    __shared__ __align__(16) float4 V[GDP_G * 4][4];
    __shared__ float N[GDP_G * 4], B[GDP_G * 4], A[GDP_G];
    const uint32_t hv = blockIdx.x, lane = threadIdx.x, wy = threadIdx.y, dv0 = blockIdx.y * 16u, tid = wy * 32u + lane;
    if (hv >= v_heads || dv0 >= v_d) return;
    const uint32_t g = lane & 7u, col = wy * 4u + (lane >> 3), dv = dv0 + col;
    const uint32_t qk_d = 128u, hqk = hv / (v_heads / qk_heads), qk_dim = qk_heads * qk_d, v_dim = v_heads * v_d;
    const float q_scale = 0.08838834764831844f; /* rsqrtf(128.0f) */
    const float a_exp = expf(a_log[hv]), dt_b = dt_bias[hv];
    float *const Sh = S_buf + (uint64_t)hv * qk_d * v_d + dv;
    float4 s[4];                                           /* the parts g, g + 8, g + 16, g + 24, of 4 key rows each */
#pragma unroll
    for (uint32_t j = 0; j < 4u; j++) {
        const float *const p = Sh + (uint64_t)((g + 8u * j) * 4u) * v_d;
        s[j] = make_float4(p[0], p[v_d], p[2u * v_d], p[3u * v_d]);
    }
    const auto dot = [&](const float4 *k) {                /* k: the same 4 parts of a key */
        float c[4];
#pragma unroll
        for (uint32_t j = 0; j < 4u; j++) c[j] = s[j].x * k[j].x + s[j].y * k[j].y + s[j].z * k[j].z + s[j].w * k[j].w;
        float sum = (c[0] + c[2]) + (c[1] + c[3]);
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
        return sum;
    };
    float4 z[GDP_G]; float4 zv = {}; float zb = 0.0f, za = 0.0f;
    const auto fetch = [&](uint32_t t0) {                  /* the next GDP_G tokens, on their way while the last ones are used */
        const uint32_t n = min((uint32_t)GDP_G, T - t0);
#pragma unroll
        for (uint32_t i = 0; i < GDP_G; i++) {
            const uint32_t t = t0 + min(i, n - 1u);
            const float *const p = wy == 3u ? q + (uint64_t)t * qk_dim + (uint64_t)hqk * qk_d
                                            : k + ((uint64_t)t * NH * qk_heads + (uint64_t)hqk * NH + min(wy, NH - 1u)) * qk_d;
            z[i] = ((const float4 *)p)[lane];
        }
        if (tid < GDP_G * 12u) {
            const uint32_t i = min(tid / 12u, n - 1u), st = min((tid % 12u) / 4u, NH - 1u), c = tid & 3u;
            zv = ((const float4 *)(v + ((uint64_t)(t0 + i) * NH * v_heads + (uint64_t)hv * NH + st) * v_d + dv0))[c];
        } else if (tid < GDP_G * 15u) {
            const uint32_t j = tid - GDP_G * 12u, i = min(j / 3u, n - 1u), st = min(j % 3u, NH - 1u);
            zb = beta_raw[(uint64_t)(t0 + i) * NH * v_heads + (uint64_t)hv * NH + st];
        } else za = dec_raw[(uint64_t)(t0 + min(tid - GDP_G * 15u, n - 1u)) * v_heads + hv];
    };
    fetch(0u);
    for (uint32_t t0 = 0; t0 < T; t0 += GDP_G) {
        const uint32_t n = min((uint32_t)GDP_G, T - t0);
        __syncthreads();                                   /* the tokens before are done */
        if (tid < GDP_G * 12u) V[tid / 12u * 4u + (tid % 12u) / 4u][tid & 3u] = zv;
        else if (tid < GDP_G * 15u) { const uint32_t j = tid - GDP_G * 12u; B[j / 3u * 4u + j % 3u] = sigmoidf(zb); }
        else {
            float ld = -a_exp * softplusf(za + dt_b);
            if (decay_lb < 0.0f && ld < decay_lb) ld = decay_lb;
            A[tid - GDP_G * 15u] = expf(ld);
        }
        float kn2[GDP_G];
#pragma unroll
        for (uint32_t i = 0; i < GDP_G; i++) {
            const float4 k4 = z[i];
            X[i * 4u + wy][lane] = k4;
            kn2[i] = k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w;
        }
        /* 8 sums over the lanes with 13 exchanges: half of them change sides each time, lane l ends with value l >> 2 */
#pragma unroll
        for (int off = 16; off > 2; off >>= 1)
#pragma unroll
            for (int j = 0; j < off / 4; j++) {
                const bool up = lane & off;
                const float keep = up ? kn2[j + off / 4] : kn2[j], give = up ? kn2[j] : kn2[j + off / 4];
                kn2[j] = keep + __shfl_xor_sync(0xffffffffu, give, off);
            }
        kn2[0] += __shfl_xor_sync(0xffffffffu, kn2[0], 2);
        kn2[0] += __shfl_xor_sync(0xffffffffu, kn2[0], 1);
        if ((lane & 3u) == 0u) N[(lane >> 2) * 4u + wy] = rsqrtf(kn2[0] + 1e-6f);
        if (t0 + GDP_G < T) fetch(t0 + GDP_G);
        __syncthreads();
        for (uint32_t i = 0; i < n; i++) {
            float4 K[NH + 1u][4]; float kinv[NH + 1u], beta[NH], vt[NH];
#pragma unroll
            for (uint32_t st = 0; st <= NH; st++) {
                const uint32_t at = i * 4u + (st == NH ? 3u : st);
#pragma unroll
                for (uint32_t j = 0; j < 4u; j++) K[st][j] = X[at][g + 8u * j];
                kinv[st] = N[at];
                if (st < NH) { beta[st] = B[at]; vt[st] = ((const float *)V[at])[col]; }
            }
            const float alpha = A[i];
#pragma unroll
            for (uint32_t j = 0; j < 4u; j++) { s[j].x *= alpha; s[j].y *= alpha; s[j].z *= alpha; s[j].w *= alpha; }
#pragma unroll
            for (uint32_t st = 0; st < NH; st++) {
                const float sk = dot(K[st]);
                const float delta_k = beta[st] * (vt[st] - sk * kinv[st]) * kinv[st];
#pragma unroll
                for (uint32_t j = 0; j < 4u; j++) {
                    const float4 k4 = K[st][j];
                    s[j].x += k4.x * delta_k; s[j].y += k4.y * delta_k; s[j].z += k4.z * delta_k; s[j].w += k4.w * delta_k;
                }
            }
            const float acc = dot(K[NH]);
            if (g == 0u) o_out[(uint64_t)(t0 + i) * v_dim + (uint64_t)hv * v_d + dv] = acc * kinv[NH] * q_scale;
        }
    }
#pragma unroll
    for (uint32_t j = 0; j < 4u; j++) {
        float *const p = Sh + (uint64_t)((g + 8u * j) * 4u) * v_d;
        p[0] = s[j].x; p[v_d] = s[j].y; p[2u * v_d] = s[j].z; p[3u * v_d] = s[j].w;
    }
}
