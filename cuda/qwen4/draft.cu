// Loading and launches of draft.h.  Weights become records (cuda/mistral5/pack.h) when they are read: Q4_K for the
// feed-forward matrices, three quarters of the draft, Q8_0 for the others, which bear 4 bits badly (test_qwen4_draft --host).
// DS4_QWEN4_DRAFT_Q8=1 keeps everything in 8 bits, DS4_QWEN4_DRAFT_Q4=1 puts attention and the way in in 4 too.
#include "draft.cuh"
#include "../mistral5/iq.h"
#include "../mistral5/pack.h"
#include "quant.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
using namespace qd;

enum { LATER = 64 };                                         // states that wait to enter the context, together
// Positions [lo, end) are known, those from `folded` on still as states of the model in `later` [tap][LATER][H].
struct qd_context {
    __half *k[LAYERS] = {}, *v[LAYERS] = {}; uint32_t lo = 0, end = 0, folded = 0, written = 0;
    float *fresh = nullptr, *later = nullptr;                // fresh: [tap][B][H], the pass that just ran
    cudaGraphExec_t graph = nullptr; int state = 0; const void *logits = nullptr; uint64_t key = 0; bool replayed = false;    // state: launches before a capture (0, 1), graph there (2), none (3)
};

namespace {
struct layer { const char *q, *k, *v, *o, *gate, *up, *down, *aconv, *mconv; const float *abase, *mbase, *in, *post, *qn, *kn; };
struct {
    bool on = false, tops = false;                           // tops: enough for qd_top, qd_row and qd_seen
    int fd = -1; uint64_t data = 0, size = 0; std::string head;
    char *arena = nullptr; size_t bytes = 0, used = 0, total = 0;
    layer l[LAYERS]; const char *fc[QD_TAPS], *select, *before, *after; const float *hidden_norm, *norm;
    int piece = 0, rows = 0;                                 // rows of a launch, rows of a prompt that count
    float *acc = nullptr, *tmp = nullptr, *tmp2 = nullptr;     // context: sum of the taps, products
    float *x = nullptr, *h = nullptr, *a = nullptr, *b = nullptr, *dyn = nullptr, *g = nullptr, *u = nullptr, *fn = nullptr, *hp = nullptr, *mx = nullptr, *value = nullptr;
    partial *part = nullptr; int *token = nullptr;
    uint32_t *mask = nullptr; params *now = nullptr;
    float *row = nullptr; int *out = nullptr; params *next = nullptr; float *line = nullptr;      // pinned
    cudaStream_t st = nullptr, own = nullptr;                  // own: of the graphs
    int big = M5R_Q4_K, mid = M5R_Q8_0, vocab = QD_VOCAB; bool four = true, graphs = true, together = true, merged = true;
    int8_t *q8 = nullptr; float2 *s8 = nullptr;              // merged: the input of the next product, written by the kernel before it
} G;
bool ok(cudaError_t e, const char *what) { if (e == cudaSuccess) return true; fprintf(stderr, "ds4: draft: %s: %s\n", what, cudaGetErrorString(e)); return false; }
#define TRY(x) do { if (!ok((x), #x)) return 0; } while (0)
#define DENSE(...) do { if (!m5iq_dense(__VA_ARGS__, G.st)) return 0; } while (0)

enum { SMALL, FLOATS, BOOK, MID, BIG };                       // records of 8 bits, floats, a codebook, records of G.mid and of G.big
int type_of(int kind) { return kind == BIG ? G.big : kind == MID ? G.mid : M5R_Q8_0; }
struct place { std::string name; int rows, cols, from, kind; const void **to; size_t at; };     // from: first column kept
size_t size_of(const place &p) {
    const size_t n = (size_t)p.rows*p.cols;
    return p.kind == FLOATS ? n*4 : p.kind == BOOK ? (size_t)p.rows*(G.four ? CODE4 : CODE) : n/256*m5r_block_bytes(type_of(p.kind));
}

bool find(const std::string &name, uint64_t bytes, uint64_t &at) {
    const size_t i = G.head.find("\"" + name + "\":{");
    if (i == std::string::npos) { fprintf(stderr, "ds4: draft: no tensor %s\n", name.c_str()); return false; }
    const size_t end = G.head.find('}', i), o = G.head.find("\"data_offsets\":[", i), t = G.head.find("\"BF16\"", i);
    unsigned long long a = 0, b = 0;
    if (end == std::string::npos || o > end || t > end || sscanf(G.head.c_str() + o + 16, "%llu,%llu", &a, &b) != 2 || b < a || b - a != bytes || G.data + b > G.size) {
        fprintf(stderr, "ds4: draft: unexpected shape for %s\n", name.c_str()); return false;
    }
    at = G.data + a; return true;
}
void q8(const float *x, int8_t *q, float &d) {
    float m = 0; for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(x[i]));
    d = m/127.0f; const float id = d > 0 ? 1.0f/d : 0.0f;
    for (int i = 0; i < 32; ++i) q[i] = (int8_t)std::lround(x[i]*id);
}
bool load(const place &p, uint64_t at, int full) {
    std::vector<uint16_t> raw((size_t)p.rows*full);
    for (size_t done = 0, n = raw.size()*2; done < n;) { const ssize_t k = pread(G.fd, (char *)raw.data() + done, n - done, (off_t)(at + done)); if (k <= 0) return false; done += (size_t)k; }
    (void)posix_fadvise(G.fd, (off_t)at, (off_t)raw.size()*2, POSIX_FADV_DONTNEED);
    const int type = type_of(p.kind); const bool records = p.kind != FLOATS && p.kind != BOOK;
    std::vector<uint8_t> rec(size_of(p)), blocks(records ? rec.size() : 0); std::vector<float> x((size_t)p.cols + 32);
    for (int r = 0; r < p.rows; ++r) {
        for (int c = 0; c < p.cols; ++c) { const uint32_t b = (uint32_t)raw[(size_t)r*full + p.from + c] << 16; memcpy(&x[c], &b, 4); }
        if (p.kind == FLOATS) memcpy(rec.data() + (size_t)r*p.cols*4, x.data(), (size_t)p.cols*4);
        else if (p.kind == BOOK && G.four) q4::code(x.data(), rec.data() + (size_t)r*CODE4);
        else if (records && type == M5R_Q4_K) for (int c = 0; c < p.cols; c += 256) q4::block(&x[c], blocks.data() + ((size_t)r*p.cols + c)/256*144);
        else for (int c = 0; c < p.cols; c += 32) {
            int8_t q[32]; float d; q8(&x[c], q, d);
            if (p.kind == BOOK) { uint8_t *const row = rec.data() + (size_t)r*CODE; memcpy(row + c, q, 32); memcpy(row + RANK + c/32*4, &d, 4); continue; }
            uint8_t *const b = blocks.data() + ((size_t)r*p.cols + c)/32*34; const __half f = __float2half(d); memcpy(b, &f, 2); memcpy(b + 2, q, 32);
        }
    }
    if (records) m5r_pack_matrix(type, blocks.data(), p.rows, p.cols, rec.data());
    return ok(cudaMemcpy(G.arena + p.at, rec.data(), rec.size(), cudaMemcpyHostToDevice), "copy");
}
template <class T> bool room(T *&p, size_t n) { G.total += n*sizeof(T); return ok(cudaMalloc(&p, n*sizeof(T)), "memory"); }
m5iq_part part_of(const char *w, int rows, float *out, int type) { m5iq_part p = {}; p.w = w; p.out = out; p.type = type; p.rows = rows; return p; }
#define BIGGER(w, rows, out) part_of(w, rows, out, G.big)
#define MIDDLE(w, rows, out) part_of(w, rows, out, G.mid)
#define SMALLER(w, rows, out) part_of(w, rows, out, M5R_Q8_0)
void forget(qd_context *c) { if (c->graph) cudaGraphExecDestroy(c->graph); c->graph = nullptr; }
}

void qd_set_stream(void *s) { G.st = (cudaStream_t)s; }
size_t qd_bytes(void) { return G.total; }
int qd_tap_of(int l) { return G.on && l >= 20 && l <= 36 && l % 4 == 0 ? l/4 - 5 : -1; }          // config: outputs of 19, 23, 27, 31, 35, read at the entry of the next one
uint32_t qd_end(const qd_context *c) { return c ? c->end : 0; }
uint32_t qd_vocab(void) { return (uint32_t)G.vocab; }
void qd_rewind(qd_context *c, uint32_t end) {
    if (!c || end >= c->end) return;
    c->end = end; c->folded = std::min(c->folded, end); c->lo = std::min(c->lo, end);
    if (c->written > end + RING) { c->lo = end; c->written = end; }      // what was there before `end` is gone from the ring
}

int qd_ready(void) {
    float *t = nullptr;
    TRY(cudaMalloc(&t, 256)); TRY(cudaMemset(t, 0, 256));
    add<<<1, 32>>>(t + 32, t, 32, 1);
    const cudaError_t ran = cudaDeviceSynchronize();
    TRY(cudaFree(t)); TRY(ran);
    return 1;
}
int qd_top_open(void) {
    if (G.tops) return 1;
    if (!room(G.mx, (size_t)B*((QD_VOCAB + 255)/256)) || !room(G.mask, QD_VOCAB/32)) return 0;
    TRY(cudaMemset(G.mask, 0, QD_VOCAB/8));
    TRY(cudaHostAlloc(&G.out, B*MOST*8 + 256, cudaHostAllocDefault)); TRY(cudaHostAlloc(&G.line, QD_VOCAB*sizeof(float), cudaHostAllocDefault));
    G.tops = true;
    return 1;
}
int qd_open(const char *path, const float *mask_row, int max_tokens) {
    if (G.on) return 1;
    const auto set = [](const char *name, int other) { const char *v = getenv(name); return v && *v ? atoi(v) : other; };
    if (set("DS4_QWEN4_DRAFT_Q8", 0)) { G.big = M5R_Q8_0; G.four = false; }
    else if (set("DS4_QWEN4_DRAFT_Q4", 0)) G.mid = M5R_Q4_K;
#ifdef __HIP_PLATFORM_AMD__
    const int graphs = set("DS4_QWEN4_GRAPHS", 0);           // hipGraph: with those of the model, or alone; to be kept if it is worth 3 %
#else
    const int graphs = 1;
#endif
    G.graphs = set("DS4_QWEN4_DRAFT_GRAPH", graphs) != 0; G.together = set("DS4_QWEN4_DRAFT_TOGETHER", 1) != 0;
    G.merged = G.together && set("DS4_QWEN4_DRAFT_MERGED", 1) != 0;
    G.vocab = std::min(std::max(set("DS4_QWEN4_DRAFT_VOCAB", 65536), 4096)/256*256, (int)QD_VOCAB);
    G.fd = open(path, O_RDONLY | O_CLOEXEC);
    uint64_t n = 0; const off_t size = G.fd >= 0 ? lseek(G.fd, 0, SEEK_END) : -1;
    if (size < 8 || pread(G.fd, &n, 8, 0) != 8 || n > (64u << 20) || n + 8 > (uint64_t)size) { fprintf(stderr, "ds4: draft: cannot read %s\n", path); return 0; }
    G.head.resize(n); G.size = (uint64_t)size; G.data = 8 + n;
    if (pread(G.fd, &G.head[0], n, 8) != (ssize_t)n) { fprintf(stderr, "ds4: draft: cannot read %s\n", path); return 0; }
    G.head.erase(std::remove(G.head.begin(), G.head.end(), ' '), G.head.end());

    std::vector<place> p; std::vector<uint64_t> at; std::vector<int> full;
    const auto want = [&](const std::string &name, int rows, int cols, int kind, const void *to, int from = 0, int whole = 0) { p.push_back({name, rows, cols, from, kind, (const void **)to, 0}); full.push_back(whole ? whole : cols); };
    for (int i = 0; i < LAYERS; ++i) {
        const std::string s = "layers." + std::to_string(i) + "."; layer &l = G.l[i];
        want(s + "self_attn.q_proj.weight", H, H, MID, &l.q); want(s + "self_attn.k_proj.weight", KV*D, H, MID, &l.k); want(s + "self_attn.v_proj.weight", KV*D, H, MID, &l.v); want(s + "self_attn.o_proj.weight", H, H, MID, &l.o);
        want(s + "mlp.gate_proj.weight", FF, H, BIG, &l.gate); want(s + "mlp.up_proj.weight", FF, H, BIG, &l.up); want(s + "mlp.down_proj.weight", H, FF, BIG, &l.down);
        want(s + "attention_conv.kernel_projection.weight", 4*GROUPS, H, SMALL, &l.aconv); want(s + "mlp_conv.kernel_projection.weight", 4*GROUPS, H, SMALL, &l.mconv);
        want(s + "attention_conv.base_kernel", 4, H, FLOATS, &l.abase); want(s + "mlp_conv.base_kernel", 4, H, FLOATS, &l.mbase);
        want(s + "input_layernorm.weight", 1, H, FLOATS, &l.in); want(s + "post_attention_layernorm.weight", 1, H, FLOATS, &l.post);
        want(s + "self_attn.q_norm.weight", 1, D, FLOATS, &l.qn); want(s + "self_attn.k_norm.weight", 1, D, FLOATS, &l.kn);
        want("fc.weight", H, H, MID, &G.fc[i], i*H, QD_TAPS*H);
    }
    want("hidden_norm.weight", 1, H, FLOATS, &G.hidden_norm); want("norm.weight", 1, H, FLOATS, &G.norm);
    want("candidate_selector.hidden_projection.weight", RANK, H, SMALL, &G.select);
    want("candidate_selector.predecessor_codebook", QD_VOCAB, RANK, BOOK, &G.before); want("candidate_selector.successor_codebook", QD_VOCAB, RANK, BOOK, &G.after);
    at.resize(p.size());
    for (size_t i = 0; i < p.size(); ++i) { if (!find(p[i].name, (uint64_t)p[i].rows*full[i]*2, at[i])) return 0; p[i].at = G.bytes; G.bytes += (size_of(p[i]) + 255)/256*256; }
    if (!room(G.arena, G.bytes)) return 0;
    for (const auto &q : p) *q.to = G.arena + q.at;
    std::atomic<int> next{0}; std::atomic<bool> good{true}; std::vector<std::thread> t; int dev = 0; cudaGetDevice(&dev);
    for (int i = 0; i < 12; ++i) t.emplace_back([&] { cudaSetDevice(dev); for (int k; good && (k = next++) < (int)p.size();) if (!load(p[k], at[k], full[k])) good = false; });
    for (auto &x : t) x.join();
    close(G.fd); G.fd = -1; G.head.clear();
    if (!good) { fprintf(stderr, "ds4: draft: cannot load %s\n", path); return 0; }

    G.piece = std::min(std::max(max_tokens, 8), 512); G.rows = std::min(std::max(max_tokens, (int)LATER), (int)WINDOW);
    if (!room(G.acc, (size_t)G.rows*H) || !room(G.tmp, (size_t)G.piece*H) || !room(G.tmp2, (size_t)G.piece*2*LAYERS*KV*D) ||
        !room(G.x, B*H) || !room(G.h, B*H) || !room(G.a, B*H) || !room(G.b, B*H) || !room(G.fn, B*H) || !room(G.dyn, B*4*GROUPS) || !room(G.g, B*FF) || !room(G.u, B*FF) || !room(G.hp, B*RANK) ||
        !room(G.value, B*MOST) || !room(G.token, B*MOST) || !room(G.part, HEADS*CHUNKS) || !room(G.now, 1) || !room(G.q8, B*FF) || !room(G.s8, B*FF/32) || !qd_top_open()) return 0;
    TRY(cudaStreamCreate(&G.own));
    TRY(cudaHostAlloc(&G.row, B*H*sizeof(float), cudaHostAllocDefault)); TRY(cudaHostAlloc(&G.next, sizeof(params), cudaHostAllocDefault));
    for (int i = 1; i < B; ++i) memcpy(G.row + i*H, mask_row, H*sizeof(float));
    G.on = true;
    return 1;
}
void qd_close(void) {
    if (!G.on && !G.tops) return;
    void *const p[] = {G.arena, G.acc, G.tmp, G.tmp2, G.x, G.h, G.a, G.b, G.fn, G.dyn, G.g, G.u, G.hp, G.mx, G.value, G.token, G.part, G.mask, G.now, G.q8, G.s8};
    for (void *q : p) cudaFree(q);
    cudaFreeHost(G.row); cudaFreeHost(G.out); cudaFreeHost(G.next); cudaFreeHost(G.line); if (G.own) cudaStreamDestroy(G.own); G = {};
}
qd_context *qd_context_new(void) {
    if (!G.on) return nullptr;
    qd_context *c = new qd_context; const size_t n = (size_t)KV*SLOTS*D*sizeof(__half);
    for (int i = 0; i < LAYERS; ++i) if (!ok(cudaMalloc(&c->k[i], n), "context") || !ok(cudaMalloc(&c->v[i], n), "context")) { qd_context_free(c); return nullptr; }
    if (!ok(cudaMalloc(&c->fresh, (size_t)QD_TAPS*B*H*4), "context") || !ok(cudaMalloc(&c->later, (size_t)QD_TAPS*LATER*H*4), "context")) { qd_context_free(c); return nullptr; }
    return c;
}
void qd_context_free(qd_context *c) { if (!c) return; forget(c); cudaFree(c->fresh); cudaFree(c->later); for (int i = 0; i < LAYERS; ++i) { cudaFree(c->k[i]); cudaFree(c->v[i]); } delete c; }

namespace {
// n states of a tap into the sum of the five, from row `to` on
int sum(int tap, const float *x, uint32_t n, uint32_t to = 0) {
    for (uint32_t i = 0; i < n; i += G.piece) {
        const int m = (int)std::min<uint32_t>(G.piece, n - i);
        const m5iq_part p = MIDDLE(G.fc[tap], H, G.tmp);
        DENSE(1, &p, x + (size_t)i*H, m, H);
        add<<<(m*H + 255)/256, 256, 0, G.st>>>(G.acc + (size_t)(to + i)*H, G.tmp, m*H, tap == 0);
    }
    return ok(cudaGetLastError(), "tap");
}
// the sums of positions pos .. pos + n - 1 become keys and values
int enter(qd_context *c, uint32_t pos, uint32_t n) {
    for (uint32_t i = 0; i < n; i += G.piece) {
        const int m = (int)std::min<uint32_t>(G.piece, n - i);
        rms<<<m, 256, 0, G.st>>>(G.tmp, G.acc + (size_t)i*H, G.hidden_norm, nullptr, nullptr);
        const auto at = [&](int l, int v) { return G.tmp2 + (size_t)(2*l + v)*m*KV*D; };
        m5iq_part p[2*LAYERS];
        for (int l = 0; l < LAYERS; ++l) { p[2*l] = MIDDLE(G.l[l].k, KV*D, at(l, 0)); p[2*l + 1] = MIDDLE(G.l[l].v, KV*D, at(l, 1)); }
        DENSE(8, p, G.tmp, m, H); DENSE(2*LAYERS - 8, p + 8, G.tmp, m, H);
        for (int l = 0; l < LAYERS; ++l) remember<<<dim3(KV, m), D, 0, G.st>>>(c->k[l], c->v[l], at(l, 0), at(l, 1), G.l[l].kn, pos + i, nullptr);
    }
    c->folded = pos + n; c->written = std::max(c->written, c->folded);
    if (c->written > RING && c->lo < c->written - RING) c->lo = c->written - RING;
    return ok(cudaGetLastError(), "context");
}
int fold(qd_context *c) {
    const uint32_t n = c->end - c->folded;
    if (!n) return 1;
    for (int t = 0; t < QD_TAPS; ++t) if (!sum(t, c->later + (size_t)t*LATER*H, n)) return 0;
    return enter(c, c->folded, n);
}
// The next states are those of position pos
void go_to(qd_context *c, uint32_t pos) {
    if (pos > c->end || pos < c->lo) { c->lo = c->end = c->folded = pos; c->written = 0; }      // a gap: only what follows counts
    else qd_rewind(c, pos);
}
}
int qd_tap(qd_context *c, int tap, const float *x, uint32_t pos, uint32_t T) {
    if (T <= B) return ok(cudaMemcpyAsync(c->fresh + (size_t)tap*B*H, x, (size_t)T*H*4, cudaMemcpyDeviceToDevice, G.st), "tap");
    return qd_tap_part(c, tap, x, pos, T, 0, T);
}
int qd_tap_part(qd_context *c, int tap, const float *x, uint32_t pos, uint32_t T, uint32_t at, uint32_t n) {
    const uint32_t skip = T > (uint32_t)G.rows ? T - G.rows : 0, from = std::max(at, skip), end = at + n;      // only the last rows count
    if (tap == 0 && at == 0) {
        go_to(c, pos);
        if (!fold(c)) return 0;
        if (skip) go_to(c, pos + skip);
    }
    if (from < end && !sum(tap, x + (size_t)(from - at)*H, end - from, from - skip)) return 0;
    if (tap != QD_TAPS - 1 || end != T) return 1;
    c->end = pos + T;
    return enter(c, pos + skip, T - skip);
}
int qd_taken(qd_context *c, uint32_t pos, uint32_t T) {
    if (T > B) return 0;
    go_to(c, pos);
    if (c->end - c->folded + T > LATER && !fold(c)) return 0;
    TRY(cudaMemcpy2DAsync(c->later + (size_t)(c->end - c->folded)*H, (size_t)LATER*H*4, c->fresh, (size_t)B*H*4, (size_t)T*H*4, QD_TAPS, cudaMemcpyDeviceToDevice, G.st));
    c->end += T;
    return 1;
}
int qd_seen(const uint32_t *mask) { return ok(cudaMemcpyAsync(G.mask, mask, QD_VOCAB/8, cudaMemcpyHostToDevice, G.st), "tokens seen"); }

namespace {
// Everything between the pinned inputs G.row and G.next and the pinned results G.out
int block(qd_context *c, float *logits, qd_head head, void *arg, cudaStream_t st) {
    TRY(cudaMemcpyAsync(G.h, G.row, B*H*sizeof(float), cudaMemcpyHostToDevice, st));
    TRY(cudaMemcpyAsync(G.now, G.next, sizeof(params), cudaMemcpyHostToDevice, st));
    // the kernels before a product leave its input in int8 in q, s, and each product comes before the next of these kernels
    int8_t *const q = G.merged ? G.q8 : nullptr; float2 *const s = G.merged ? G.s8 : nullptr;
    const auto dense = [&](int n, const m5iq_part *p, const float *x, int cols) {
        if (q) m5iq_lend(x, B, cols, q, s);
        const int done = G.together ? m5iq_dense_rows(n, p, x, B, cols, st) : m5iq_dense(n, p, x, B, cols, st);
        m5iq_lend(nullptr, 0, 0, nullptr, nullptr);
        return done != 0;
    };
    float *x = G.x, *h = G.h;
    if (G.merged) rms<<<B, 256, 0, st>>>(x, h, G.l[0].in, q, s);
    for (int i = 0; i < LAYERS; ++i) {
        const layer &l = G.l[i];
        if (!G.merged) rms<<<B, 256, 0, st>>>(x, h, l.in, q, s);
        m5iq_part p[3] = {SMALLER(l.aconv, 4*GROUPS, G.dyn)};
        if (!dense(1, p, x, H)) return 0;
        conv<<<B, 256, 0, st>>>(G.a, x, G.dyn, l.abase, nullptr, q, s);
        float *const k = G.u, *const v = G.u + B*KV*D;
        p[0] = MIDDLE(l.q, H, G.b); p[1] = MIDDLE(l.k, KV*D, k); p[2] = MIDDLE(l.v, KV*D, v);
        if (!dense(3, p, G.a, H)) return 0;
        if (G.merged) heads<<<dim3(HEADS + KV, B), D, 0, st>>>(G.a, G.b, l.qn, c->k[i], c->v[i], k, v, l.kn, G.now);
        else {
            remember<<<dim3(KV, B), D, 0, st>>>(c->k[i], c->v[i], k, v, l.kn, 0, G.now);
            queries<<<dim3(HEADS, B), D, 0, st>>>(G.a, G.b, l.qn, G.now);
        }
        look<<<dim3(HEADS, CHUNKS), 256, 0, st>>>(G.part, G.a, c->k[i], c->v[i], G.now);
        merge<<<dim3(HEADS, B), D, 0, st>>>(G.b, G.part, q, s);
        p[0] = MIDDLE(l.o, H, G.a);
        if (!dense(1, p, G.b, H)) return 0;
        if (G.merged) conv_rms<<<B, 256, 0, st>>>(h, x, G.a, G.dyn + 2*GROUPS, l.abase + 2*H, l.post, q, s);
        else {
            conv<<<B, 256, 0, st>>>(x, G.a, G.dyn + 2*GROUPS, l.abase + 2*H, h, nullptr, nullptr);
            std::swap(x, h);
            rms<<<B, 256, 0, st>>>(x, h, l.post, q, s);
        }
        p[0] = SMALLER(l.mconv, 4*GROUPS, G.dyn);
        if (!dense(1, p, x, H)) return 0;
        conv<<<B, 256, 0, st>>>(G.a, x, G.dyn, l.mbase, nullptr, q, s);
        p[0] = BIGGER(l.gate, FF, G.g); p[1] = BIGGER(l.up, FF, G.u);
        if (!dense(2, p, G.a, H)) return 0;
        gated<<<(B*FF + 255)/256, 256, 0, st>>>(G.g, G.g, G.u, B*FF, q, s);
        p[0] = BIGGER(l.down, H, G.a);
        if (!dense(1, p, G.g, FF)) return 0;
        const bool last = i == LAYERS - 1;
        if (G.merged) conv_rms<<<B, 256, 0, st>>>(h, last ? G.fn : x, G.a, G.dyn + 2*GROUPS, l.mbase + 2*H, last ? G.norm : G.l[i + 1].in, q, s);
        else {
            conv<<<B, 256, 0, st>>>(x, G.a, G.dyn + 2*GROUPS, l.mbase + 2*H, h, nullptr, nullptr);
            std::swap(x, h);
        }
    }
    if (!G.merged) rms<<<B, 256, 0, st>>>(G.fn, h, G.norm, q, s);
    TRY(cudaGetLastError());
    const m5iq_part p = SMALLER(G.select, RANK, G.hp);
    if (q) m5iq_lend(G.fn + H, B - 1, H, q + H, s + H/32);       // the head and the selector read the same rows
    const int good = head(arg, G.fn + H, logits, st) && (G.together ? m5iq_dense_rows(1, &p, G.fn + H, B - 1, H, st) : m5iq_dense(1, &p, G.fn + H, B - 1, H, st));
    m5iq_lend(nullptr, 0, 0, nullptr, nullptr);
    if (!good) return 0;
    const rules R = {G.mask, G.now, 0.0f, 0, {}};
    maxima<<<dim3((G.vocab/256 + 8)/8, B - 1), 256, 0, st>>>(G.mx, logits, G.vocab, R);
    best<<<B - 1, 256, 0, st>>>(G.token, G.value, logits, G.mx, G.vocab, TOP, R);
    walk<<<1, 256, 0, st>>>(G.out, (float *)G.out + B, G.token, G.value, G.hp, G.before, G.after, G.four, G.mask, G.now);
    return ok(cudaGetLastError(), "block");
}
// The launches of `block` become a graph instead of running.
bool capture(qd_context *c, float *logits, qd_head head, void *arg) {
    if (!ok(cudaStreamBeginCapture(G.own, cudaStreamCaptureModeThreadLocal), "capture")) return false;
    const int done = block(c, logits, head, arg, G.own);
    cudaGraph_t g = nullptr;
    const bool good = ok(cudaStreamEndCapture(G.own, &g), "end of capture") && done && g && ok(cudaGraphInstantiate(&c->graph, g, nullptr, nullptr, 0), "graph");
    if (g) cudaGraphDestroy(g);
    if (!good) { c->graph = nullptr; (void)cudaGetLastError(); }
    return good;
}
}
int qd_replayed(const qd_context *c) { return c->replayed; }
const float *qd_states(void) { return G.fn + H; }
int qd_propose(qd_context *c, const float *anchor_row, int anchor, float penalty, float *logits, qd_head head, void *arg, uint64_t key, int *token, float *prob) {
    if (!G.on || anchor < 0 || anchor >= QD_VOCAB || !fold(c)) return 0;
    memcpy(G.row, anchor_row, H*sizeof(float));
    *G.next = {c->lo, c->end, anchor, penalty};
    if (!G.graphs) c->state = 3;
    if (c->logits != logits || c->key != key) { forget(c); if (c->state != 3) c->state = 0; c->logits = logits; c->key = key; }
    if (c->state == 1) c->state = capture(c, logits, head, arg) ? 2 : 3;
    c->replayed = false;
    if (c->state == 2) {                                      // after what the stream still has to do; G.own waits for the default one, and is waited for by it
        const cudaStream_t on = G.st ? G.st : G.own;
        c->replayed = ok(cudaGraphLaunch(c->graph, on), "replay") && ok(cudaStreamSynchronize(on), "replay");
        if (!c->replayed) { forget(c); c->state = 3; }
    }
    if (!c->replayed) {
        if (!block(c, logits, head, arg, G.st)) return 0;
        TRY(cudaStreamSynchronize(G.st));
        if (c->state == 0) c->state = 1;
    }
    memcpy(token, G.out, (B - 1)*4); memcpy(prob, G.out + B, (B - 1)*4);
    return 1;
}
int qd_top_start(const float *logits, uint32_t rows, int k, const int *seen, float penalty) {
    if (!G.tops || rows > B || k < 1 || k > MOST || (penalty != 0.0f && !seen)) return 0;
    rules R = {G.mask, nullptr, penalty, penalty != 0.0f ? (int)rows : 0, {}};
    for (int i = 0; i < R.n; ++i) R.tok[i] = seen[i];
    maxima<<<dim3((QD_VOCAB/256 + 8)/8, rows), 256, 0, G.st>>>(G.mx, logits, QD_VOCAB, R);
    best<<<rows, 256, 0, G.st>>>(G.out, (float *)G.out + B*MOST, logits, G.mx, QD_VOCAB, k, R);
    return ok(cudaGetLastError(), "best values");
}
void qd_top_take(uint32_t rows, int k, int *token, float *value) { memcpy(token, G.out, rows*k*4); memcpy(value, G.out + B*MOST, rows*k*4); }
int qd_top(const float *logits, uint32_t rows, int k, const int *seen, float penalty, int *token, float *value) {
    if (!qd_top_start(logits, rows, k, seen, penalty)) return 0;
    TRY(cudaStreamSynchronize(G.st));
    qd_top_take(rows, k, token, value);
    return 1;
}
int qd_row(const float *logits, float *to, size_t n) {
    if (!G.tops || n > QD_VOCAB) return 0;
    TRY(cudaMemcpyAsync(G.line, logits, n*4, cudaMemcpyDeviceToHost, G.st)); TRY(cudaStreamSynchronize(G.st));
    memcpy(to, G.line, n*4);
    return 1;
}
