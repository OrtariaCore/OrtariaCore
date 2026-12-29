// What the packed experts of Qwen4 and Mistral 5 ask of ds4_cuda.cu, for the only card ds4_rocm.cu drives.
#pragma once
#include <map>
#include <string>

extern int g_n_gpus;                                        // ds4_rocm_compat.cu
static cudaStream_t g_decode_graph_stream, g_decode_graph_side_stream;
static cudaEvent_t g_decode_graph_side_ev;
static int g_decode_graph_capturing, g_decode_graph_side;
static cudaStream_t cuda_decode_stream(void);               // ds4_deepseek41_cuda.cuh
static inline cudaStream_t cuda_decode_graph_target(void) { return g_decode_graph_side ? g_decode_graph_side_stream : g_decode_graph_stream; }

// Graphs that are not recorded.  Between begin() and end() the launches go at once to the stream of the graphs, or to the one beside it.
// hipGraph would save the host some time for each launch; nothing here depends on it.  begin() never returns 1: the caller always launches.
// ds4_gpu_decode_graphs_supported() (ds4_rocm_compat.cu) stays 0: only the callers that know this mode use it.
#ifdef DS4_ROCM_QWEN4_PACKED         /* else ds4_rocm_compat.cu */
extern "C" int ds4_gpu_decode_graph_begin(const ds4_decode_graph_key *key) {
    if (!key || g_decode_graph_capturing) return -1;
    if (!g_decode_graph_stream && !cuda_ok(cudaStreamCreate(&g_decode_graph_stream), "decode stream create")) { g_decode_graph_stream = NULL; return -1; }
    g_decode_graph_capturing = 1;
    return 0;
}
extern "C" int ds4_gpu_decode_graph_end(const ds4_decode_graph_key *key) {
    if (!key || !g_decode_graph_capturing) return -1;
    g_decode_graph_capturing = 0;
    return 0;
}
extern "C" void ds4_gpu_decode_graph_abort(const ds4_decode_graph_key *key) { (void)key; g_decode_graph_capturing = 0; }
extern "C" void ds4_gpu_decode_graphs_invalidate(void) {}
#endif

// 0 before the first begin(): there is no stream yet, and the launches go one after the other.
extern "C" int ds4_gpu_decode_graph_side(int on) {
    if (on == g_decode_graph_side) return on;
    if (on) {
        if (!g_decode_graph_stream) return 0;
        if (!g_decode_graph_side_stream && (cudaEventCreateWithFlags(&g_decode_graph_side_ev, cudaEventDisableTiming) != cudaSuccess ||
                                            cudaStreamCreate(&g_decode_graph_side_stream) != cudaSuccess)) {
            g_decode_graph_side_stream = NULL;
            (void)cudaGetLastError();
            return 0;
        }
        return g_decode_graph_side = 1;
    }
    g_decode_graph_side = 0;
    return cuda_ok(cudaEventRecord(g_decode_graph_side_ev, g_decode_graph_side_stream), "side stream event") &&
           cuda_ok(cudaStreamWaitEvent(g_decode_graph_stream, g_decode_graph_side_ev, 0), "side stream wait") ? 0 : -1;
}

/* A tensor over memory of the device in use that belongs to someone else. */
extern "C" ds4_gpu_tensor *ds4_gpu_tensor_wrap(void *ptr, uint64_t bytes, const ds4_gpu_tensor *like) {
    ds4_gpu_tensor *t = ptr && like ? (ds4_gpu_tensor *)calloc(1, sizeof(*t)) : NULL;
    if (t) { t->ptr = ptr; t->bytes = bytes; t->owner = 0; }
    return t;
}

#include "../cuda/ds4_spans.cuh"
#include "../cuda/ds4_moves.cuh"
