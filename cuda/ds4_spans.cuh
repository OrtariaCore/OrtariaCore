// Graphs of the launches of Qwen4.  Included by ds4_cuda.cu and by ds4_rocm.cu, which give the streams and g_decode_graph_capturing.
#pragma once
#ifdef __HIP_PLATFORM_AMD__
#define DS4_SPANS_WANTED(v) ((v) && (v)[0] == '1')          // off until a Radeon has shown that hipGraph gains something
#else
#define DS4_SPANS_WANTED(v) (!((v) && (v)[0] == '0'))
#endif

/* Graphs of any stretch of launches, found by the bytes of a key: every address and every argument of the launches must
 * follow from the key.  begin: 1 it was replayed, 0 the launches that follow are captured until end, -1 launch them as
 * usual.  end: 1 the stretch ran; 0 nothing ran, launch it again. */
struct cuda_span { cudaGraphExec_t exec = NULL; int state = 0; };
static std::map<std::string, cuda_span> g_spans;
static cuda_span *g_span_now = NULL;
static int g_spans_on = -1;
static uint64_t g_span_replays = 0, g_span_captures = 0;
extern "C" void ds4_gpu_spans_drop(void) {
    if (g_spans.empty()) return;
    (void)cudaDeviceSynchronize();
    for (auto &e : g_spans) if (e.second.exec) (void)cudaGraphExecDestroy(e.second.exec);
    g_spans.clear();
}
extern "C" void ds4_gpu_spans_count(uint64_t *captures, uint64_t *replays) { *captures = g_span_captures; *replays = g_span_replays; }
extern "C" int ds4_gpu_span_begin(const void *key, size_t bytes) {
    if (g_spans_on < 0) { const char *v = getenv("DS4_QWEN4_GRAPHS"); g_spans_on = DS4_SPANS_WANTED(v) && g_n_gpus == 1; }
    if (!g_spans_on || g_decode_graph_capturing || g_span_now) return -1;
    cuda_span &e = g_spans[std::string((const char *)key, bytes)];
    if (e.state == 3) return -1;
    if (e.state == 0) { e.state = g_spans.size() > 1024 ? 3 : 1; return -1; }
    if (e.state == 2) {
        if (!cuda_ok(cudaGraphLaunch(e.exec, g_decode_graph_stream), "span replay")) { (void)cudaGraphExecDestroy(e.exec); e.exec = NULL; e.state = 3; return -1; }
        g_span_replays++;
        return 1;
    }
    if (!g_decode_graph_stream && !cuda_ok(cudaStreamCreate(&g_decode_graph_stream), "span stream")) { g_decode_graph_stream = NULL; e.state = 3; return -1; }
    if (!cuda_ok(cudaStreamBeginCapture(g_decode_graph_stream, cudaStreamCaptureModeThreadLocal), "span capture")) { e.state = 3; return -1; }
    g_decode_graph_capturing = 1;
    g_span_now = &e;
    return 0;
}
extern "C" int ds4_gpu_span_end(int keep) {
    cuda_span *const e = g_span_now;
    if (!e) return 0;
    g_span_now = NULL;
    g_decode_graph_capturing = 0;
    cudaGraph_t graph = NULL;
    e->state = 3;
    bool ok = cuda_ok(cudaStreamEndCapture(g_decode_graph_stream, &graph), "span capture end") && graph && keep;
    ok = ok && cuda_ok(cudaGraphInstantiate(&e->exec, graph, NULL, NULL, 0), "span graph");
    if (graph) (void)cudaGraphDestroy(graph);
    if (!ok) { (void)cudaGetLastError(); e->exec = NULL; return 0; }
    if (!cuda_ok(cudaGraphLaunch(e->exec, g_decode_graph_stream), "span launch")) { (void)cudaGraphExecDestroy(e->exec); e->exec = NULL; return 0; }
    e->state = 2;
    g_span_captures++;
    return 1;
}
