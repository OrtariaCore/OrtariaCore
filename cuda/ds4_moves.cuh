// Memory of the host and copies of experts between the RAM and the card, for the packed experts.  Included by ds4_cuda.cu and by ds4_rocm.cu.
#pragma once
#ifdef DS4_WIN_CARD
#include "../os/windows/ds4_win_gpu.h"
#endif

extern "C" int ds4_gpu_host_register(void *ptr, uint64_t bytes) {
    if (!ptr || !bytes) return 0;
    return cuda_ok(cudaHostRegister(ptr, (size_t)bytes, cudaHostRegisterDefault), "host register");
}

extern "C" void ds4_gpu_host_unregister(void *ptr) {
    if (ptr) (void)cudaHostUnregister(ptr);
}

/* Async H2D on the legacy compute stream; data must be pinned and stay valid
 * until the stream reaches the copy. */
extern "C" int ds4_gpu_tensor_write_async(ds4_gpu_tensor *tensor, uint64_t offset, const void *data, uint64_t bytes) {
    if (!tensor || !data || offset > tensor->bytes || bytes > tensor->bytes - offset) return 0;
    return cuda_ok(cudaMemcpyAsync((char *)tensor->ptr + offset, data, (size_t)bytes,
                                   cudaMemcpyHostToDevice, (cudaStream_t)0), "tensor write async");
}

extern "C" void *ds4_gpu_host_alloc(uint64_t bytes) {
    void *p = NULL;
    if (!bytes) return NULL;
#ifdef __HIP_PLATFORM_AMD__
    /* the processor watches small buffers while kernels write them: they must be coherent */
    const unsigned flags = bytes < (16u << 20) ? cudaHostAllocMapped : cudaHostAllocDefault;
#else
    const unsigned flags = cudaHostAllocDefault;
#endif
#ifdef DS4_WIN_CARD
    return ds4_win_host_alloc(bytes, flags);        /* it may be ordinary memory: Windows limits what the card reads by itself */
#endif
    if (cudaHostAlloc(&p, (size_t)bytes, flags) != cudaSuccess) {
        (void)cudaGetLastError();
        return NULL;
    }
    return p;
}

extern "C" void ds4_gpu_host_free(void *ptr) {
#ifdef DS4_WIN_CARD
    if (ptr) ds4_win_host_free(ptr);
    return;
#endif
    if (ptr) (void)cudaFreeHost(ptr);
}

/* Mistral 5 RAM tier: two non-blocking copy streams.  H2D (RAM -> VRAM slot) is
 * on the critical path; the legacy compute stream waits on its event.  The victim
 * write-back (VRAM -> scratch -> RAM) runs on the D2H stream and overlaps later
 * compute (PCIe is full duplex, the 3090 has two copy engines). */
static cudaStream_t g_m5_h2d_stream, g_m5_d2h_stream;
static cudaEvent_t  g_m5_h2d_ev[2], g_m5_d2h_ev[2];
static cudaEvent_t  g_m5_bank_h2d_ev[16], g_m5_bank_comp_ev[16];
static cudaEvent_t  g_m5_router_ev, g_m5_h2d_ready_ev;
static uint32_t     g_m5_swap_batch;

static inline cudaStream_t m5_compute_stream(int use_graph_stream) {
    return (use_graph_stream && g_decode_graph_stream) ? cuda_decode_graph_target() : (cudaStream_t)0;
}

/* All of them or none: they are published only when each is there, so that a second call after a failure does not take a part for the whole. */
static int m5_swap_streams_init(void) {
    static bool ready = false;
    if (ready) return 1;
    cudaStream_t stream[2] = {};
    cudaEvent_t event[2 + 2 + 16 + 16 + 2] = {};
    const int events = (int)(sizeof(event) / sizeof(event[0]));
    cudaError_t err = cudaSuccess;
    for (int i = 0; i < 2 && err == cudaSuccess; i++) err = cudaStreamCreateWithFlags(&stream[i], cudaStreamNonBlocking);
    for (int i = 0; i < events && err == cudaSuccess; i++) err = cudaEventCreateWithFlags(&event[i], cudaEventDisableTiming);
    cudaEvent_t *const h2d = event, *const d2h = h2d + 2, *const bank_h2d = d2h + 2, *const bank_comp = bank_h2d + 16, *const last = bank_comp + 16;
    for (int i = 0; i < 2 && err == cudaSuccess; i++) err = cudaEventRecord(d2h[i], stream[1]);
    for (int i = 0; i < 16 && err == cudaSuccess; i++) err = cudaEventRecord(bank_comp[i], (cudaStream_t)0);
    if (err != cudaSuccess) {
        fprintf(stderr, "ds4: streams and events for the copies of experts: %s\n", cudaGetErrorString(err));
        for (int i = 0; i < events; i++) if (event[i]) (void)cudaEventDestroy(event[i]);
        for (int i = 0; i < 2; i++) if (stream[i]) (void)cudaStreamDestroy(stream[i]);
        (void)cudaGetLastError();
        return 0;
    }
    for (int i = 0; i < 2; i++) { g_m5_h2d_ev[i] = h2d[i]; g_m5_d2h_ev[i] = d2h[i]; }
    for (int i = 0; i < 16; i++) { g_m5_bank_h2d_ev[i] = bank_h2d[i]; g_m5_bank_comp_ev[i] = bank_comp[i]; }
    g_m5_router_ev = last[0];
    g_m5_h2d_ready_ev = last[1];
    g_m5_h2d_stream = stream[0];
    g_m5_d2h_stream = stream[1];
    ready = true;
    return 1;
}

extern "C" int ds4_gpu_m5_read_top_idx_async(const ds4_gpu_tensor *top_idx, void *host_pinned,
                                             uint64_t bytes, int use_graph_stream) {
    if (!top_idx || !host_pinned || bytes > top_idx->bytes) return 0;
    if (!m5_swap_streams_init()) return 0;
    cudaStream_t cs = m5_compute_stream(use_graph_stream);
    if (cudaMemcpyAsync(host_pinned, top_idx->ptr, (size_t)bytes, cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
        return cuda_ok(cudaGetLastError(), "m5 top_idx async d2h");
    }
    return cuda_ok(cudaEventRecord(g_m5_router_ev, cs), "m5 router event record");
}

extern "C" int ds4_gpu_m5_wait_top_idx(void) {
    if (!g_m5_router_ev) return 1;
    return cuda_ok(cudaEventSynchronize(g_m5_router_ev), "m5 router event sync");
}

extern "C" int ds4_gpu_m5_slots_upload_and_sync(ds4_gpu_tensor *slots_gpu,
                                                uint64_t off1, const void *src1, uint64_t bytes1,
                                                uint64_t off2, const void *src2, uint64_t bytes2,
                                                int use_graph_stream) {
    if (!slots_gpu) return 0;
    if (!m5_swap_streams_init()) return 0;
    if (bytes1 && src1) {
        if (off1 > slots_gpu->bytes || bytes1 > slots_gpu->bytes - off1) return 0;
        if (cudaMemcpyAsync((char *)slots_gpu->ptr + off1, src1, (size_t)bytes1,
                            cudaMemcpyHostToDevice, g_m5_h2d_stream) != cudaSuccess) {
            return cuda_ok(cudaGetLastError(), "m5 slots upload 1");
        }
    }
    if (bytes2 && src2) {
        if (off2 > slots_gpu->bytes || bytes2 > slots_gpu->bytes - off2) return 0;
        if (cudaMemcpyAsync((char *)slots_gpu->ptr + off2, src2, (size_t)bytes2,
                            cudaMemcpyHostToDevice, g_m5_h2d_stream) != cudaSuccess) {
            return cuda_ok(cudaGetLastError(), "m5 slots upload 2");
        }
    }
    if (cudaEventRecord(g_m5_h2d_ready_ev, g_m5_h2d_stream) != cudaSuccess) {
        return cuda_ok(cudaGetLastError(), "m5 h2d ready record");
    }
    cudaStream_t cs = m5_compute_stream(use_graph_stream);
    return cuda_ok(cudaStreamWaitEvent(cs, g_m5_h2d_ready_ev, 0), "m5 compute wait h2d");
}

extern "C" int ds4_gpu_m5_expert_upload(ds4_gpu_tensor *pool, uint64_t offset, const void *src, uint64_t bytes) {
    if (!pool || !src || offset > pool->bytes || bytes > pool->bytes - offset) return 0;
    return cuda_ok(cudaMemcpy((char *)pool->ptr + offset, src, (size_t)bytes, cudaMemcpyHostToDevice),
                   "m5 expert upload");
}

/* Each word is mixed with its index, then summed: the order of the threads does not matter (as in cuda/glimmer/state.cuh). */
static __device__ __forceinline__ uint64_t m5_print_mix(uint64_t x) {
    x ^= x >> 33; x *= 0xFF51AFD7ED558CCDull; x ^= x >> 33; x *= 0xC4CEB9FE1A85EC53ull;
    return x ^ x >> 33;
}
static __global__ void m5_print_kernel(const uint32_t *__restrict__ w, uint64_t n, uint64_t tag, unsigned long long *out) {
    const uint64_t step = (uint64_t)gridDim.x*blockDim.x;
    uint64_t a = 0, b = 0;
    for (uint64_t i = (uint64_t)blockIdx.x*blockDim.x + threadIdx.x; i < n; i += step) {
        const uint64_t m = m5_print_mix(w[i] + (i + 1)*0x9E3779B97F4A7C15ull + tag);
        a += m; b += m5_print_mix(m ^ w[i]);
    }
    atomicAdd(out, (unsigned long long)a); atomicAdd(out + 1, (unsigned long long)b);
}
extern "C" int ds4_gpu_m5_weights_print(const void *model_map, uint32_t n, const uint64_t *offsets, const uint64_t *sizes, uint64_t out[2]) {
    std::vector<const uint32_t *> at(n);
    for (uint32_t i = 0; i < n; i++) {
        for (const cuda_model_range &r : g_model_ranges)
            if (r.host_base == model_map && r.device_ptr && offsets[i] >= r.offset && offsets[i] + sizes[i] <= r.offset + r.bytes)
                at[i] = (const uint32_t *)(r.device_ptr + (offsets[i] - r.offset));
        if (!at[i] || ((uintptr_t)at[i] | sizes[i]) % 4u) return 0;
    }
    unsigned long long *sum = NULL, host[2] = {0, 0};
    if (cudaMalloc(&sum, sizeof(host)) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    cudaError_t err = cudaMemcpy(sum, host, sizeof(host), cudaMemcpyHostToDevice);
    for (uint32_t i = 0; i < n; i++) m5_print_kernel<<<1024, 256>>>(at[i], sizes[i] / 4u, (uint64_t)(i + 1u) << 40, sum);
    if (err == cudaSuccess) err = cudaGetLastError();
    if (err == cudaSuccess) err = cudaMemcpy(host, sum, sizeof(host), cudaMemcpyDeviceToHost);
    cudaFree(sum);
    if (!cuda_ok(err, "m5 weights print")) return 0;
    out[0] += host[0]; out[1] += host[1];
    return 1;
}

/* DS4_M5_BUS_SLOW=n: each copy of an expert is made n times, to measure what a bus n times slower would give. */
static int m5_bus_times(void) {
    static int n = 0;
    if (!n) {
        const char *e = getenv("DS4_M5_BUS_SLOW");
        n = e && atoi(e) > 1 ? atoi(e) : 1;
    }
    return n;
}
static cudaError_t m5_bus_copy(void *to, const void *from, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
    cudaError_t err = cudaSuccess;
    for (int i = m5_bus_times(); i > 0 && err == cudaSuccess; i--) err = cudaMemcpyAsync(to, from, bytes, kind, stream);
    return err;
}

/* Swap n experts: VRAM slot vslot[i] <-> RAM buffers ram_up[i]/ram_dn[i].
 * After the call (in stream order) the VRAM slot holds the former RAM expert
 * and the RAM buffers hold the former VRAM expert.  Batches of scr_n go
 * through a ping-pong VRAM scratch (each half scr_n/2 slots). */
extern "C" int ds4_gpu_m5_expert_swap_ex(ds4_gpu_tensor *up_pool, ds4_gpu_tensor *dn_pool,
                                         uint64_t up_bytes, uint64_t dn_bytes,
                                         ds4_gpu_tensor *scr_up, ds4_gpu_tensor *scr_dn, uint32_t scr_n,
                                         uint32_t n, const int32_t *vslot,
                                         void *const *ram_up, void *const *ram_dn,
                                         int need_raw_sync, int defer_compute_wait) {
    if (!n) return 1;
    if (!m5_swap_streams_init()) return 0;
    const uint32_t half = scr_n / 2u ? scr_n / 2u : 1u;
    char *up = (char *)up_pool->ptr, *dn = (char *)dn_pool->ptr;
    char *su = (char *)scr_up->ptr, *sd = (char *)scr_dn->ptr;
    /* RAW: only serialize H2D behind previous batch's D2H if a requested RAM slot was
     * recently written back; otherwise PCIe runs full duplex across consecutive layers. */
    if (need_raw_sync && g_m5_swap_batch &&
        cudaStreamWaitEvent(g_m5_h2d_stream, g_m5_d2h_ev[(g_m5_swap_batch - 1u) & 1u], 0) != cudaSuccess) return 0;
    for (uint32_t b0 = 0; b0 < n; b0 += half) {
        const uint32_t bn = (n - b0) < half ? (n - b0) : half;
        const uint32_t h = g_m5_swap_batch++ & 1u;
        /* halves of the buffer, not of n experts: the next call may bring experts of another size */
        char *bsu = su + (uint64_t)h * (scr_up->bytes / 2u);
        char *bsd = sd + (uint64_t)h * (scr_dn->bytes / 2u);
        /* scratch half h must have been drained by its previous D2H batch */
        if (cudaStreamWaitEvent(g_m5_h2d_stream, g_m5_d2h_ev[h], 0) != cudaSuccess) return 0;
        for (uint32_t i = 0; i < bn; i++) {
            const uint64_t v = (uint64_t)vslot[b0 + i];
            if (cudaMemcpyAsync(bsu + i * up_bytes, up + v * up_bytes, up_bytes, cudaMemcpyDeviceToDevice, g_m5_h2d_stream) != cudaSuccess ||
                cudaMemcpyAsync(bsd + i * dn_bytes, dn + v * dn_bytes, dn_bytes, cudaMemcpyDeviceToDevice, g_m5_h2d_stream) != cudaSuccess) return 0;
        }
        for (uint32_t i = 0; i < bn; i++) {
            const uint64_t v = (uint64_t)vslot[b0 + i];
            if (m5_bus_copy(up + v * up_bytes, ram_up[b0 + i], up_bytes, cudaMemcpyHostToDevice, g_m5_h2d_stream) != cudaSuccess ||
                m5_bus_copy(dn + v * dn_bytes, ram_dn[b0 + i], dn_bytes, cudaMemcpyHostToDevice, g_m5_h2d_stream) != cudaSuccess) return 0;
        }
        if (cudaEventRecord(g_m5_h2d_ev[h], g_m5_h2d_stream) != cudaSuccess) return 0;
        if (cudaStreamWaitEvent(g_m5_d2h_stream, g_m5_h2d_ev[h], 0) != cudaSuccess) return 0;
        for (uint32_t i = 0; i < bn; i++) {
            if (m5_bus_copy(ram_up[b0 + i], bsu + i * up_bytes, up_bytes, cudaMemcpyDeviceToHost, g_m5_d2h_stream) != cudaSuccess ||
                m5_bus_copy(ram_dn[b0 + i], bsd + i * dn_bytes, dn_bytes, cudaMemcpyDeviceToHost, g_m5_d2h_stream) != cudaSuccess) return 0;
        }
        if (cudaEventRecord(g_m5_d2h_ev[h], g_m5_d2h_stream) != cudaSuccess) return 0;
    }
    if (defer_compute_wait) return 1;
    /* compute (legacy stream 0) waits for the last H2D batch (stream order covers earlier ones) */
    return cuda_ok(cudaStreamWaitEvent((cudaStream_t)0, g_m5_h2d_ev[(g_m5_swap_batch - 1u) & 1u], 0), "m5 swap wait");
}

extern "C" int ds4_gpu_m5_expert_swap(ds4_gpu_tensor *up_pool, ds4_gpu_tensor *dn_pool,
                                      uint64_t up_bytes, uint64_t dn_bytes,
                                      ds4_gpu_tensor *scr_up, ds4_gpu_tensor *scr_dn, uint32_t scr_n,
                                      uint32_t n, const int32_t *vslot,
                                      void *const *ram_up, void *const *ram_dn) {
    return ds4_gpu_m5_expert_swap_ex(up_pool, dn_pool, up_bytes, dn_bytes,
                                     scr_up, scr_dn, scr_n, n, vslot, ram_up, ram_dn, 1, 0);
}

/* Fill free or scratch VRAM slots from RAM (H2D only, no D2D/D2H write-back). */
extern "C" int ds4_gpu_m5_expert_fill_ex(ds4_gpu_tensor *up_pool, ds4_gpu_tensor *dn_pool,
                                         uint64_t up_bytes, uint64_t dn_bytes,
                                         uint32_t n, const int32_t *vslot,
                                         void *const *ram_up, void *const *ram_dn,
                                         int need_raw_sync, int defer_compute_wait) {
    if (!n) return 1;
    if (!m5_swap_streams_init()) return 0;
    if (need_raw_sync && g_m5_swap_batch &&
        cudaStreamWaitEvent(g_m5_h2d_stream, g_m5_d2h_ev[(g_m5_swap_batch - 1u) & 1u], 0) != cudaSuccess) return 0;
    char *up = (char *)up_pool->ptr, *dn = (char *)dn_pool->ptr;
    for (uint32_t i = 0; i < n; i++) {
        const uint64_t v = (uint64_t)vslot[i];
        if (m5_bus_copy(up + v * up_bytes, ram_up[i], up_bytes, cudaMemcpyHostToDevice, g_m5_h2d_stream) != cudaSuccess ||
            m5_bus_copy(dn + v * dn_bytes, ram_dn[i], dn_bytes, cudaMemcpyHostToDevice, g_m5_h2d_stream) != cudaSuccess) return 0;
    }
    if (defer_compute_wait) return 1;
    const uint32_t h = g_m5_swap_batch++ & 1u;
    if (cudaEventRecord(g_m5_h2d_ev[h], g_m5_h2d_stream) != cudaSuccess) return 0;
    return cuda_ok(cudaStreamWaitEvent((cudaStream_t)0, g_m5_h2d_ev[h], 0), "m5 fill wait");
}

extern "C" int ds4_gpu_m5_expert_fill(ds4_gpu_tensor *up_pool, ds4_gpu_tensor *dn_pool,
                                      uint64_t up_bytes, uint64_t dn_bytes,
                                      uint32_t n, const int32_t *vslot,
                                      void *const *ram_up, void *const *ram_dn) {
    return ds4_gpu_m5_expert_fill_ex(up_pool, dn_pool, up_bytes, dn_bytes,
                                     n, vslot, ram_up, ram_dn, 1, 0);
}

/* Streaming H2D-only prefill ping-pong bank helpers (up to 16 banks; ZERO D2H, ZERO hotlist eviction). */
extern "C" int ds4_gpu_m5_stream_sync_prev_d2h(void) {
    if (!m5_swap_streams_init()) return 0;
    if (cudaStreamWaitEvent(g_m5_h2d_stream, g_m5_d2h_ev[0], 0) != cudaSuccess ||
        cudaStreamWaitEvent(g_m5_h2d_stream, g_m5_d2h_ev[1], 0) != cudaSuccess) {
        return cuda_ok(cudaGetLastError(), "m5 stream sync prev d2h");
    }
    return 1;
}

extern "C" int ds4_gpu_m5_stream_bank_h2d(ds4_gpu_tensor *up_pool, ds4_gpu_tensor *dn_pool,
                                          uint64_t up_bytes, uint64_t dn_bytes,
                                          uint32_t bank_id, uint32_t bank_slot0, uint32_t n,
                                          void *const *ram_up, void *const *ram_dn) {
    if (!n) return 1;
    if (!m5_swap_streams_init()) return 0;
    const uint32_t b = bank_id & 15u;
    if (cudaStreamWaitEvent(g_m5_h2d_stream, g_m5_bank_comp_ev[b], 0) != cudaSuccess) {
        return cuda_ok(cudaGetLastError(), "m5 stream bank wait comp");
    }
    char *up = (char *)up_pool->ptr, *dn = (char *)dn_pool->ptr;
    for (uint32_t i = 0; i < n; i++) {
        const uint64_t v = (uint64_t)(bank_slot0 + i);
        if (m5_bus_copy(up + v * up_bytes, ram_up[i], up_bytes, cudaMemcpyHostToDevice, g_m5_h2d_stream) != cudaSuccess ||
            m5_bus_copy(dn + v * dn_bytes, ram_dn[i], dn_bytes, cudaMemcpyHostToDevice, g_m5_h2d_stream) != cudaSuccess) {
            return cuda_ok(cudaGetLastError(), "m5 stream bank h2d");
        }
    }
    return cuda_ok(cudaEventRecord(g_m5_bank_h2d_ev[b], g_m5_h2d_stream), "m5 stream bank h2d rec");
}

extern "C" int ds4_gpu_m5_stream_bank_wait_h2d(uint32_t bank_id) {
    if (!m5_swap_streams_init()) return 0;
    const uint32_t b = bank_id & 15u;
    return cuda_ok(cudaStreamWaitEvent(cuda_decode_stream(), g_m5_bank_h2d_ev[b], 0), "m5 stream wait h2d");
}

extern "C" int ds4_gpu_m5_stream_bank_mark_comp(uint32_t bank_id) {
    if (!m5_swap_streams_init()) return 0;
    const uint32_t b = bank_id & 15u;
    return cuda_ok(cudaEventRecord(g_m5_bank_comp_ev[b], cuda_decode_stream()), "m5 stream mark comp");
}

extern "C" int ds4_gpu_m5_stream_map_upload(ds4_gpu_tensor *dev_buf, const void *host_pinned, uint64_t bytes) {
    if (!dev_buf || !host_pinned || bytes > dev_buf->bytes) return 0;
    if (!bytes) return 1;
    return cuda_ok(cudaMemcpyAsync(dev_buf->ptr, host_pinned, (size_t)bytes,
                                   cudaMemcpyHostToDevice, cuda_decode_stream()),
                   "m5 stream map upload");
}

/* Deferred D2H writeback for single-copy-engine GPUs (RTX 3090):
 * Stage D2D(victim -> swap_scr) + H2D(ram -> vslot) on g_m5_h2d_stream without
 * starting D2H during MoE layers 4..39; flush all D2H at once before w->output
 * so D2H runs during the 4ms zero-H2D window (LM head + MTP draft + Dense L0..3). */
extern "C" int ds4_gpu_m5_expert_swap_defer_stage(ds4_gpu_tensor *up_pool, ds4_gpu_tensor *dn_pool,
                                                  uint64_t up_bytes, uint64_t dn_bytes,
                                                  ds4_gpu_tensor *scr_up, ds4_gpu_tensor *scr_dn,
                                                  uint32_t half_id, uint32_t scr_slot0, uint32_t n,
                                                  const int32_t *vslot, void *const *ram_up, void *const *ram_dn,
                                                  int need_raw_sync, int wait_half_free) {
    if (!n) return 1;
    if (!m5_swap_streams_init()) return 0;
    const uint32_t h = half_id & 1u;
    if (wait_half_free &&
        cudaStreamWaitEvent(g_m5_h2d_stream, g_m5_d2h_ev[h], 0) != cudaSuccess) {
        return cuda_ok(cudaGetLastError(), "m5 defer wait half");
    }
    if (need_raw_sync &&
        cudaStreamWaitEvent(g_m5_h2d_stream, g_m5_d2h_ev[h ^ 1u], 0) != cudaSuccess) {
        return cuda_ok(cudaGetLastError(), "m5 defer raw sync");
    }
    char *up = (char *)up_pool->ptr, *dn = (char *)dn_pool->ptr;
    char *su = (char *)scr_up->ptr + (uint64_t)scr_slot0 * up_bytes;
    char *sd = (char *)scr_dn->ptr + (uint64_t)scr_slot0 * dn_bytes;
    for (uint32_t i = 0; i < n; i++) {
        const uint64_t v = (uint64_t)vslot[i];
        if (cudaMemcpyAsync(su + i * up_bytes, up + v * up_bytes, up_bytes, cudaMemcpyDeviceToDevice, g_m5_h2d_stream) != cudaSuccess ||
            cudaMemcpyAsync(sd + i * dn_bytes, dn + v * dn_bytes, dn_bytes, cudaMemcpyDeviceToDevice, g_m5_h2d_stream) != cudaSuccess) {
            return cuda_ok(cudaGetLastError(), "m5 defer d2d");
        }
    }
    for (uint32_t i = 0; i < n; i++) {
        const uint64_t v = (uint64_t)vslot[i];
        if (m5_bus_copy(up + v * up_bytes, ram_up[i], up_bytes, cudaMemcpyHostToDevice, g_m5_h2d_stream) != cudaSuccess ||
            m5_bus_copy(dn + v * dn_bytes, ram_dn[i], dn_bytes, cudaMemcpyHostToDevice, g_m5_h2d_stream) != cudaSuccess) {
            return cuda_ok(cudaGetLastError(), "m5 defer h2d");
        }
    }
    return 1;
}

extern "C" int ds4_gpu_m5_expert_swap_defer_flush(ds4_gpu_tensor *scr_up, ds4_gpu_tensor *scr_dn,
                                                  uint64_t up_bytes, uint64_t dn_bytes,
                                                  uint32_t half_id, uint32_t scr_slot0, uint32_t n,
                                                  void *const *ram_up, void *const *ram_dn) {
    if (!n) return 1;
    if (!m5_swap_streams_init()) return 0;
    const uint32_t h = half_id & 1u;
    if (cudaEventRecord(g_m5_h2d_ev[h], g_m5_h2d_stream) != cudaSuccess ||
        cudaStreamWaitEvent(g_m5_d2h_stream, g_m5_h2d_ev[h], 0) != cudaSuccess) {
        return cuda_ok(cudaGetLastError(), "m5 defer flush sync");
    }
    char *su = (char *)scr_up->ptr + (uint64_t)scr_slot0 * up_bytes;
    char *sd = (char *)scr_dn->ptr + (uint64_t)scr_slot0 * dn_bytes;
    for (uint32_t i = 0; i < n; i++) {
        if (m5_bus_copy(ram_up[i], su + i * up_bytes, up_bytes, cudaMemcpyDeviceToHost, g_m5_d2h_stream) != cudaSuccess ||
            m5_bus_copy(ram_dn[i], sd + i * dn_bytes, dn_bytes, cudaMemcpyDeviceToHost, g_m5_d2h_stream) != cudaSuccess) {
            return cuda_ok(cudaGetLastError(), "m5 defer d2h");
        }
    }
    return cuda_ok(cudaEventRecord(g_m5_d2h_ev[h], g_m5_d2h_stream), "m5 defer d2h rec");
}
