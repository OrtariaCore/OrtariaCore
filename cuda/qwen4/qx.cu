// Loading, places and launches of qx.h.  Credits: see qx.cuh and cuda/mistral5/pack.h.
#include "qx.cuh"
#include "../mistral5/iq.h"
#include "../mistral5/iq_batch.cuh"
#include "to_q8.h"
#include "lend.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>
#ifdef DS4_WIN_CARD
#include "../../os/windows/ds4_win_gpu.h"
#endif
#include "../../ds4_ram_watch.h"
using namespace qx;

namespace {
enum { THREADS = 12, STAGE = 80, FLIGHT = 24 };
double number(const char *name, double by_default, double low, double high) { const char *v = getenv(name); const double x = v && *v ? atof(v) : by_default; return x < low ? low : x > high ? high : x; }
const double KEEP = number("DS4_QWEN4_KEEP", 0.95, 0.5, 0.9999);        // of a score, a pass
const double PROMPT = number("DS4_QWEN4_PROMPT_PASSES", 2, 0.1, 1000);  // passes a chunk of a prompt counts for
const bool WAVES = number("DS4_QWEN4_WAVES", 1, 0, 1) > 0;                // of absent experts, in a decoded pass
const double ADMIT2 = [] { const double n = number("DS4_QWEN4_ADMIT2", 0, 0, 100000); return n == 1 ? 32 : n; }();      // an absent expert enters when it is missed twice in that many passes (1: 32), or by two tokens at once.  0: at once
const bool WIDE_STAGE = number("DS4_QWEN4_WIDE_STAGE", 1, 0, 1) > 0;      // a prompt that has places lent: the stage is twice as large, the second half of it there too
const bool AHEAD = number("DS4_QWEN4_AHEAD", 1, 0, 1) > 0;                // a prompt layer by layer: the copy of absent experts of the next layer starts before its choices
const bool SPLIT = number("DS4_QWEN4_SPLIT", 1, 0, 1) > 0;                // the shared expert of a single token in two blocks
const double QUOTA = number("DS4_QWEN4_QUOTA", 0.7, 0, 1);              // of its even share: what a layer always keeps on the card
struct entry { uint64_t off, bytes, row_bytes; const char *dev; int packed; uint32_t rows; };
struct shape { size_t bytes; int n = 0, nv = 0, nh = 0, own = 0, twice = 0, spare = 0; char *v = nullptr, *h = nullptr, *second = nullptr, *lent = nullptr; std::vector<int> owner; std::vector<float> score; };   // experts of one size, whatever their layer; the places from `own` on are in `lent`; twice: how many experts of the card have a second copy in memory; its first `spare` copies are in `second`: nothing needs them
struct expert { int shape = 0, v = -1, h = -1, stage = -1; float score = 0; double seen = 0, missed = -1e18; };      // missed: the pass that last had to bring it
struct swap_t { int in, out, stage, home; cudaEvent_t e; };   // `in` waits in `stage` for the place of `out`, whose bytes go to `home`
struct limbo { int stage; cudaEvent_t e; };
struct lowest { bool known = false; float score = 0; int v = -1; };   // the place of a layer with the smallest score

struct engine {
    bool on = false, full = false, copies = false;
    const void *map = nullptr; int layers = 0;
    cudaStream_t st = nullptr, in = nullptr, out = nullptr; cudaEvent_t placed = nullptr;      // placed: the last copy into a place
    std::vector<entry> dense; char *arena = nullptr; size_t arena_bytes = 0;
    int up_type[QX_LAYERS] = {}, down_type[QX_LAYERS] = {}; const char *shared[QX_LAYERS] = {}; const char **table = nullptr;    // table: on the card, full only
    std::vector<shape> shapes; std::vector<expert> x;
    char *host = nullptr, *second = nullptr; size_t host_bytes = 0, second_bytes = 0;      // second: copies that can be given up while the model loads, not in host_bytes
    std::atomic<size_t> host_written{0}, second_written{0};      // while it loads
    char *lent = nullptr, *stage2 = nullptr; size_t lent_bytes = 0; bool away = false;                                              // away: a prompt has it
    char *stage = nullptr; size_t stage_one = 0; std::vector<int> stage_free; std::deque<limbo> waiting; std::vector<swap_t> swaps; std::vector<cudaEvent_t> events;
    float inc = 1; double passes = 0; int held[QX_LAYERS] = {}, quota = 0; lowest low[QX_LAYERS];
    int8_t *xq = nullptr, *h = nullptr; float2 *xs = nullptr, *hs = nullptr; xjobs *J = nullptr;                  // passes of at most QX_ROWS tokens
    float *halves = nullptr; int *ended = nullptr;          // the shared expert in two blocks: sums of each, how many ended
    int *told = nullptr, *count = nullptr; int seq = 0;      // pinned: flag, then the choices; count: on the card, what the flag is set from
    int max_tokens = 0; int8_t *tq = nullptr, *pq = nullptr, *ph = nullptr; float2 *ts = nullptr, *ps = nullptr, *phs = nullptr; int *lists = nullptr, *plists = nullptr;   // prompts
    bool borrows = false; int borrowed = 0;                   // tq .. phs are in the scratch of the caller, for that many tokens: qx_share
    int max_pairs = 0, major = 0, alone = 0; int *mlists = nullptr, *mplists = nullptr;                                      // prompts layer by layer, `major` tokens at once
    bool lost = false;                                        // a copy failed between two places: see lose()
    qx_stats stats = {};
} E;

bool ok(cudaError_t e, const char *what) { if (e == cudaSuccess) return true; fprintf(stderr, "ds4: Qwen4 packed: %s: %s\n", what, cudaGetErrorString(e)); return false; }
#define TRY(x) do { if (!ok((x), #x)) return 0; } while (0)
// The tables name the owner of a place only once its bytes are there.  When a copy fails on the way, some place may hold the bytes of
// one expert and the name of another: from then on nothing is computed with any of them.
bool lose(const char *what) {
    if (!E.lost) fprintf(stderr, "ds4: Qwen4 packed: %s: the card failed while experts were moving, their places are not known any more.  This process gives no more answers: start it again\n", what);
    E.lost = true;
    return false;
}
bool copied(cudaError_t e, const char *what) { return ok(e, what) || lose(what); }
#define WAIT(x) do { if (!copied((x), #x)) return 0; } while (0)      // the error of a wait may be that of a copy before it
bool over(cudaEvent_t e) {
    const cudaError_t r = cudaEventQuery(e);
#ifdef __HIP_PLATFORM_AMD__
    if (r == cudaErrorNotReady) (void)cudaGetLastError();             // HIP may keep that as the last error, and the next launch would be blamed
#endif
    return r == cudaSuccess || (r != cudaErrorNotReady && !copied(r, "expert copy"));      // done, or never will be
}
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

bool read_at(int fd, uint64_t pos, uint8_t *to, size_t n) {
    for (size_t done = 0; done < n;) {
        const ssize_t k = pread(fd, to + done, n - done, (off_t)(pos + done));
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return false;
        done += (size_t)k;
    }
    (void)posix_fadvise(fd, (off_t)pos, (off_t)n, POSIX_FADV_DONTNEED);
    return true;
}
template <class F> bool parallel(int n, F f) {
    std::atomic<int> next{0}; std::atomic<bool> good{true}; std::vector<std::thread> t; int dev = 0; cudaGetDevice(&dev);
    for (int i = 0; i < THREADS; ++i) t.emplace_back([&] { cudaSetDevice(dev); std::vector<uint8_t> a, b; for (int k; good && (k = next++) < n;) if (!f(k, a, b)) good = false; });
    for (auto &x : t) x.join();
    return good;
}
size_t glu_size(int type) { return (size_t)QX_FF*(QX_WIDTH/256)*m5r_block_bytes(type); }
size_t down_size(int type) { return (size_t)QX_WIDTH*(QX_FF/256)*m5r_block_bytes(type); }
// gates, up, down of expert e, packed one after the other
bool read_expert(const qx_tensor &g, const qx_tensor &u, const qx_tensor &d, int e, std::vector<uint8_t> &raw, std::vector<uint8_t> &rec) {
    const size_t a = glu_size(g.type), b = down_size(d.type);
    raw.resize(std::max(a, b)); rec.resize(2*a + b);
    if (!read_at(g.fd, g.pos + e*a, raw.data(), a)) return false;
    m5r_pack_matrix(g.type, raw.data(), QX_FF, QX_WIDTH, rec.data());
    if (!read_at(u.fd, u.pos + e*a, raw.data(), a)) return false;
    m5r_pack_matrix(g.type, raw.data(), QX_FF, QX_WIDTH, rec.data() + a);
    if (!read_at(d.fd, d.pos + e*b, raw.data(), b)) return false;
    m5r_pack_matrix(d.type, raw.data(), QX_WIDTH, QX_FF, rec.data() + 2*a);
    return true;
}
bool packable(const qx_tensor &t) {
    if (!m5r_block_bytes(t.type) || t.cols % 256 || t.rows < 32) return false;
    return t.type != M5R_BF16 || !strstr(t.name, "_up");      // the last mixer reads its BF16 as it is
}
uint64_t raw_row(const qx_tensor &t) { return t.rows ? t.bytes/t.rows : t.bytes; }

std::atomic<bool> wide_weights{false};
// mixers8: hyper-connections in Q4_K become Q8_0, found at the offsets their rows have in the file
bool load_dense(const qx_tensor *dense, int n_dense, bool mixers8, char **arena, size_t *arena_bytes) {
    struct piece { const qx_tensor *t; size_t at; uint32_t first, rows; int packed; bool to8; };
    std::vector<piece> p; size_t total = 0; const size_t before = E.dense.size();
    const auto add = [&](const qx_tensor *t, uint32_t first, uint32_t rows, int packed, bool to8) {
        const uint64_t rb = raw_row(*t), kept = to8 ? t->cols/32*34 : rb;
        p.push_back({t, total, first, rows, packed, to8});
        E.dense.push_back({t->off + first*rb, rows*kept, kept, (const char *)total, packed, rows});
        total += (rows*kept + 255)/256*256;
    };
    for (int i = 0; i < n_dense; ++i) {
        const qx_tensor *t = &dense[i];
        const bool to8 = mixers8 && t->type == M5R_Q4_K && strstr(t->name, "hc_"); const int type = to8 ? M5R_Q8_0 : t->type;
        if (!packable(*t)) { add(t, 0, t->rows ? t->rows : 1, 0, false); continue; }
        const uint32_t whole = type == M5R_BF16 ? t->rows : t->rows/32*32;
        add(t, 0, whole, M5R_BASE + type, to8);
        if (whole < t->rows) add(t, whole, t->rows - whole, 0, to8);      // the 4 rows of injections after the 256 of the mixers
    }
    if (!ok(cudaMalloc(arena, total), "dense weights")) return false;
    *arena_bytes = total;
    char *const base = *arena;
    for (size_t i = before; i < E.dense.size(); ++i) E.dense[i].dev = base + (size_t)E.dense[i].dev;
    std::sort(E.dense.begin(), E.dense.end(), [](const entry &x, const entry &y) { return x.off < y.off; });
    return parallel((int)p.size(), [&](int i, std::vector<uint8_t> &raw, std::vector<uint8_t> &rec) {
        const piece &q = p[i]; const uint64_t rb = raw_row(*q.t); size_t n = q.rows*rb;
        raw.resize(n);
        if (!read_at(q.t->fd, q.t->pos + q.first*rb, raw.data(), n)) { fprintf(stderr, "ds4: cannot read %s\n", q.t->name); return false; }
        if (q.to8) { std::vector<uint8_t> o((size_t)q.rows*(q.t->cols/32*34)); qx_q4k_q8(raw.data(), o.data(), (size_t)q.rows*q.t->cols); raw.swap(o); n = raw.size(); }
        const uint8_t *from = raw.data();
        if (q.packed == M5R_BASE + M5R_BF16) {               // iq_half.cuh: 64 times a weight must be a half
            if (!qx_half_holds((const uint16_t *)raw.data(), n/2) && !wide_weights.exchange(true)) fprintf(stderr, "ds4: Qwen4 packed: %s has weights of 1024 or more: BF16 matrices by the older kernel\n", q.t->name);
        }
        if (q.packed) { rec.resize(n); m5r_pack_matrix(q.packed - M5R_BASE, raw.data(), q.rows, q.t->cols, rec.data()); from = rec.data(); }
        return ok(cudaMemcpy(base + q.at, from, n, cudaMemcpyHostToDevice), "dense copy");
    });
}

int id_of(int l, int e) { return l*QX_EXPERTS + e; }
char *place(const shape &z, int v) { return v < z.own ? z.v + (size_t)v*z.bytes : z.lent + (size_t)(v - z.own)*z.bytes; }
const char *where(const expert &x) { return x.stage >= 0 ? E.stage + (size_t)x.stage*E.stage_one : x.v >= 0 ? place(E.shapes[x.shape], x.v) : nullptr; }
char *home(const expert &x) { const shape &z = E.shapes[x.shape]; return x.h < z.spare ? z.second + (size_t)x.h*z.bytes : z.h + (size_t)(x.h - z.spare)*z.bytes; }

// ---- One more layer, all of it on the card whatever the others do: the predictor --------------------------------------------
enum { MORE = QX_LAYERS - 1 };
// Its experts serve a decoded pass only: with `lend`, prompts have their place, that many bytes at least, and a copy in memory brings them back.
struct { bool on = false; char *arena = nullptr, *experts = nullptr; size_t arena_bytes = 0, bytes = 0; const char **table = nullptr; std::vector<entry> before;      // before: E.dense without it
         size_t held = 0, lend = 0; char *copy = nullptr; bool away = false; } M;
#ifdef DS4_WIN_CARD
// The experts in memory are pinned up to a point.  A copy is made in two parts where it crosses it, or the end of the pinned part of the predictor.
size_t win_pinned = 0, win_second_pinned = 0, win_more_pinned = 0;
cudaError_t win_copy(void *to, const void *from, size_t n, cudaMemcpyKind kind, cudaStream_t st) {
    if (kind != cudaMemcpyDeviceToDevice) {
        const char *const p = kind == cudaMemcpyDeviceToHost ? (const char *)to : (const char *)from;
        for (const char *const end : {E.host ? E.host + win_pinned : nullptr, E.second ? E.second + win_second_pinned : nullptr, M.copy ? M.copy + win_more_pinned : nullptr}) if (end && p < end && end < p + n) {
            const size_t a = end - p; const cudaError_t e = cudaMemcpyAsync(to, from, a, kind, st);
            return e != cudaSuccess ? e : cudaMemcpyAsync((char *)to + a, (const char *)from + a, n - a, kind, st);
        }
    }
    return cudaMemcpyAsync(to, from, n, kind, st);
}
#define cudaMemcpyAsync win_copy
#define cudaHostUnregister(p) ds4_win_unpin_start(p, (p) == E.host ? win_pinned : (p) == E.second ? win_second_pinned : win_more_pinned)
#endif
void more_close() { if (M.copy) { cudaHostUnregister(M.copy); munmap(M.copy, M.held); } cudaFree(M.arena); cudaFree(M.experts); cudaFree(M.table); if (!M.before.empty()) E.dense = M.before; M = {}; }
bool more_known(const qx_layer &q) {
    return m5r_block_bytes(q.gate.type) && m5r_block_bytes(q.down.type) && q.up.type == q.gate.type && q.sh_gate.type == q.gate.type && q.sh_up.type == q.gate.type && q.sh_down.type == q.down.type;
}
bool more_open(const qx_tensor *dense, int n_dense, const qx_layer &q, size_t lend) {
    const int one = QX_EXPERTS + 1; const size_t n = 2*glu_size(q.gate.type) + down_size(q.down.type);
    if (E.layers > MORE || !more_known(q)) { fprintf(stderr, "ds4: Qwen4 predictor: types %d %d\n", q.gate.type, q.down.type); return false; }
    M.before = E.dense;
    M.held = one*n; if (lend) M.lend = std::max(lend, M.held);
    if (!load_dense(dense, n_dense, true, &M.arena, &M.arena_bytes) || !ok(cudaMalloc(&M.experts, std::max(M.lend, M.held)), "predictor")) return false;
    if (lend) {
        void *const c = mmap(0, M.held, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (c == MAP_FAILED) return ok(cudaErrorMemoryAllocation, "copy of the predictor");
#ifdef DS4_WIN_CARD
        win_more_pinned = ds4_win_pin_start(c, M.held, "copy of the predictor");
#else
        if (!ok(cudaHostRegister(c, M.held, cudaHostRegisterDefault), "copy of the predictor")) { munmap(c, M.held); return false; }
#endif
        M.copy = (char *)c;
    }
    // its shared expert has the type of the others: one more job like them
    if (!parallel(one, [&](int e, std::vector<uint8_t> &raw, std::vector<uint8_t> &rec) {
        const bool good = e == QX_EXPERTS ? read_expert(q.sh_gate, q.sh_up, q.sh_down, 0, raw, rec) : read_expert(q.gate, q.up, q.down, e, raw, rec);
        if (good && M.copy) memcpy(M.copy + e*n, rec.data(), n);
        return good && ok(cudaMemcpy(M.experts + e*n, rec.data(), n, cudaMemcpyHostToDevice), "predictor");
    })) return false;
    std::vector<const char *> t(one); for (int e = 0; e < one; ++e) t[e] = M.experts + e*n;
    if (!ok(cudaMalloc(&M.table, one*sizeof t[0]), "table") || !ok(cudaMemcpy(M.table, t.data(), one*sizeof t[0], cudaMemcpyHostToDevice), "table")) return false;
    E.up_type[MORE] = q.gate.type; E.down_type[MORE] = q.down.type; M.bytes = M.arena_bytes + std::max(M.lend, M.held);
    return M.on = true;
}

// The RAM while the experts are read (ds4_ram_watch.h): they are written as they come, so others may take their place meanwhile.  When it
// falls short the second copies go; without any left the load stops, and what was written goes back at once.
struct ram_watch {
    enum { WORK = 384 };                                     // MiB: what the process takes after the experts, not counted before (qx_host_room leaves more)
    std::shared_mutex use;                                   // shared: a thread writes an expert in memory
    std::mutex mu; std::condition_variable wake; bool done = false; std::thread th;
    std::atomic<bool> stop{false};
    size_t left() const { return E.host_bytes + E.second_bytes - E.host_written - E.second_written + ((size_t)WORK << 20); }
    void drop_second() {
        for (auto &x : E.x) if (x.h >= 0 && x.h < E.shapes[x.shape].spare) x.h = -1;
        for (auto &z : E.shapes) { z.twice = z.nv - z.own; }      // those of the lent places stay
        munmap(E.second, E.second_bytes); E.second = nullptr; E.second_bytes = 0; E.second_written = 0; E.copies = false;
    }
    void look() {
        if (stop) return;
        ds4_ram_now now = ds4_ram_look();
        if (ds4_ram_fits(&now, left())) return;
        std::unique_lock<std::shared_mutex> all(use);
        if (E.second) {
            fprintf(stderr, "ds4: RAM is short while loading (%s): Qwen4 gives up %.0f MiB of second copies of experts\n", ds4_ram_limit(now.group), (double)E.second_bytes/1048576.0);
            const int64_t back = (int64_t)(size_t)E.second_written; drop_second(); now.room += back; now.low += back;
            if (ds4_ram_fits(&now, left())) return;
        }
        stop = !ds4_ram_holds("Qwen4", "loading", E.host_written, left());
        if (stop && E.host) { munmap(E.host, E.host_bytes); E.host = nullptr; }
    }
    void start() {
        look();
        if (!stop) th = std::thread([this] {
            std::unique_lock<std::mutex> g(mu);
            while (!wake.wait_for(g, std::chrono::milliseconds(DS4_RAM_EVERY_MS), [this] { return done; })) { g.unlock(); look(); g.lock(); if (stop) break; }
        });
    }
    bool end() { if (th.joinable()) { { std::lock_guard<std::mutex> g(mu); done = true; } wake.notify_all(); th.join(); look(); } return !stop; }
    ~ram_watch() { (void)end(); }
};
uint64_t expert_cap() { const char *v = getenv("DS4_QWEN4_EXPERT_MIB"); return v ? strtoull(v, 0, 10) << 20 : UINT64_MAX; }
bool load_experts(const qx_open_args *a) {
    const int L = a->n_layers;
    E.x.assign((size_t)L*QX_EXPERTS, expert());
    std::map<size_t, int> of; size_t total = 0, most = 0, shared = 0;
    for (int l = 0; l < L; ++l) {
        const qx_layer &q = a->layer[l];
        if (!q.used) continue;
        if (q.gate.type != q.up.type || !m5r_block_bytes(q.gate.type) || !m5r_block_bytes(q.down.type) || q.sh_gate.type != M5R_Q8_0 || q.sh_up.type != M5R_Q8_0 || q.sh_down.type != M5R_Q8_0) {
            fprintf(stderr, "ds4: Qwen4 packed: layer %d has types %d %d %d, shared %d\n", l, q.gate.type, q.up.type, q.down.type, q.sh_gate.type); return false;
        }
        E.up_type[l] = q.gate.type; E.down_type[l] = q.down.type;
        const size_t n = 2*glu_size(q.gate.type) + down_size(q.down.type);
        if (!of.count(n)) { of[n] = (int)E.shapes.size(); E.shapes.push_back({n}); }
        const int s = of[n];
        for (int e = 0; e < QX_EXPERTS; ++e) E.x[id_of(l, e)].shape = s;
        E.shapes[s].n += QX_EXPERTS; total += n*QX_EXPERTS; most = std::max(most, n); shared += 2*glu_size(M5R_Q8_0) + down_size(M5R_Q8_0);
    }
    if (a->profile) if (FILE *f = fopen(a->profile, "rb")) {
        std::vector<float> s(E.x.size());
        if (fread(s.data(), 4, s.size(), f) == s.size()) for (size_t i = 0; i < s.size(); ++i) E.x[i].score = s[i];
        fclose(f);
    }
    char *sh = nullptr;
    if (!ok(cudaMalloc(&sh, shared), "shared experts")) return false;
    E.stage_one = (most + 4095)/4096*4096;
    const auto room_for = [&](size_t reserve) {
        size_t free_b = 0, all_b = 0; cudaMemGetInfo(&free_b, &all_b);
        const size_t slack = 64u << 20;
        return std::min<uint64_t>(free_b > reserve + slack ? free_b - reserve - slack : 0, expert_cap());
    };
    size_t budget = room_for(a->reserve);
    if (M.on && total > budget && !getenv("DS4_QWEN4_EXPERT_MIB") && total <= budget + M.bytes + a->more_reserve) {
        fprintf(stderr, "ds4: Qwen4 predictor: given up, all the experts are on the card without it\n");
        more_close(); budget = room_for(a->reserve - a->more_reserve);
    }
    E.full = total <= budget;
    if (!E.full) {
        if (budget < (STAGE + 512)*E.stage_one) { fprintf(stderr, "ds4: Qwen4 packed: %.2f GiB of the card left for the experts, too little\n", budget/1073741824.0); return false; }
        if (!ok(cudaMalloc(&E.stage, STAGE*E.stage_one), "expert stage")) return false;
        for (int i = STAGE - 1; i >= 0; --i) E.stage_free.push_back(i);
    }
    size_t lent_all = 0;                                     // the scratch, then the second half of the stage
    int how = 0; budget = qx_card_holds(total, budget, a->lend, a->kept, STAGE*E.stage_one, WIDE_STAGE, a->host_limit, expert_cap(), &how);
    if (how) {
        const size_t scratch = (a->lend + 255)/256*256; lent_all = scratch + (how == 2 ? STAGE*E.stage_one : 0);
        if (!ok(cudaMalloc(&E.lent, lent_all), "lent places")) return false;
        E.lent_bytes = a->lend; if (how == 2) E.stage2 = E.lent + scratch;
    }
    const double part = E.full ? 1.0 : std::min(1.0, (double)budget/total);
    E.quota = (int)(QUOTA*part*QX_EXPERTS);
    E.copies = !E.full && qx_copies_all(total, a->host_limit, a->host_spare);
    size_t held = 0, lent_at = 0, twice = 0, twice_all = 0;
    if (!E.full && !E.copies) {
        const size_t on = (size_t)(total*part);
        twice = qx_twice_bytes(total - on, on, a->host_limit, a->host_spare);
        if (const char *v = getenv("DS4_QWEN4_TWICE_MIB")) twice = std::min(twice, (size_t)strtoull(v, 0, 10) << 20);      // 0: only those that the lent places need
    }
    for (auto &s : E.shapes) {
        s.nv = E.full ? s.n : std::min(s.n, (int)(s.n*part)); s.nh = E.full ? 0 : E.copies ? s.n : s.n - s.nv;
        s.owner.assign(s.nv, -1); s.score.assign(s.nv, 0);
        s.own = s.nv;
        if (E.lent) { const size_t of = (size_t)((double)lent_all*((double)s.n*s.bytes/total))/256*256; s.lent = E.lent + lent_at; s.own -= std::min(s.nv, (int)(of/s.bytes)); lent_at += of; }
        // those of the lent places at least: when a prompt has the places, memory holds their experts
        if (!E.full && !E.copies) { s.twice = std::max(s.nv - s.own, std::min(s.nv, (int)(twice*((double)s.n*s.bytes/total)/s.bytes))); s.nh += s.twice; twice_all += s.twice*s.bytes; }
        if (!ok(cudaMalloc(&s.v, std::max<size_t>(1, s.own*s.bytes)), "experts")) return false;
        s.spare = E.full ? 0 : E.copies ? s.own : s.twice - (s.nv - s.own);
        held += s.nv*s.bytes; E.host_bytes += (s.nh - s.spare)*s.bytes; E.second_bytes += s.spare*s.bytes;
    }
    if (E.host_bytes + E.second_bytes) {
        if (a->host_limit && E.host_bytes + E.second_bytes > a->host_limit) {
            ds4_ram_report("ram_short", "Qwen4", "start", E.host_bytes + E.second_bytes, a->host_limit, ds4_ram_look().group);
            fprintf(stderr, "ds4: Qwen4 packed: %.2f GiB of experts do not fit the card, more than the %.2f GiB allowed in memory\n", (E.host_bytes + E.second_bytes)/1073741824.0, a->host_limit/1073741824.0);
            return false;
        }
    }
    if (E.second_bytes) {
        E.second = (char *)mmap(0, E.second_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (E.second == MAP_FAILED) { E.second = nullptr; return ok(cudaErrorMemoryAllocation, "second copies of experts"); }
        (void)madvise(E.second, E.second_bytes, MADV_HUGEPAGE);
        size_t at = 0; for (auto &s : E.shapes) { s.second = E.second + at; at += s.spare*s.bytes; }
    }
    if (E.host_bytes) {
        E.host = (char *)mmap(0, E.host_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (E.host == MAP_FAILED) { E.host = nullptr; return ok(cudaErrorMemoryAllocation, "host experts"); }
        (void)madvise(E.host, E.host_bytes, MADV_HUGEPAGE);
        size_t at = 0; for (auto &s : E.shapes) { s.h = E.host + at; at += (s.nh - s.spare)*s.bytes; }
    }
    // the best scores on the card; without scores, every layer gets its share
    std::vector<int> used(E.shapes.size(), 0);
    for (size_t s = 0; s < E.shapes.size(); ++s) {
        std::vector<int> ids; for (size_t i = 0; i < E.x.size(); ++i) if (a->layer[i/QX_EXPERTS].used && E.x[i].shape == (int)s) ids.push_back((int)i);
        std::stable_sort(ids.begin(), ids.end(), [](int p, int q) { return E.x[p].score != E.x[q].score ? E.x[p].score > E.x[q].score : p % QX_EXPERTS < q % QX_EXPERTS; });
        shape &z = E.shapes[s]; int h = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            expert &x = E.x[ids[i]];
            if ((int)i < z.nv) { ++E.held[ids[i]/QX_EXPERTS]; x.v = (int)i; z.owner[i] = ids[i]; z.score[i] = x.score; if (E.copies || (int)i >= z.nv - z.twice) x.h = h++; } else x.h = h++;
        }
    }
    std::vector<int> layers; for (int l = 0; l < L; ++l) if (a->layer[l].used) layers.push_back(l);
    { size_t at = 0; for (int l : layers) { E.shared[l] = sh + at; at += 2*glu_size(M5R_Q8_0) + down_size(M5R_Q8_0); } }
    const int one = QX_EXPERTS + 1;
    ram_watch W;
    if (E.host || E.second) W.start();
    if (W.stop || !parallel((int)layers.size()*one, [&](int i, std::vector<uint8_t> &raw, std::vector<uint8_t> &rec) {
        const int l = layers[i/one], e = i % one; const qx_layer &q = a->layer[l];
        if (e == QX_EXPERTS) return read_expert(q.sh_gate, q.sh_up, q.sh_down, 0, raw, rec) && ok(cudaMemcpy((void *)E.shared[l], rec.data(), rec.size(), cudaMemcpyHostToDevice), "shared expert");
        if (!read_expert(q.gate, q.up, q.down, e, raw, rec)) { fprintf(stderr, "ds4: cannot read expert %d of layer %d\n", e, l); return false; }
        const expert &x = E.x[id_of(l, e)];
        {
            std::shared_lock<std::shared_mutex> g(W.use);
            if (W.stop) return false;
            if (x.h >= 0) { const bool two = x.h < E.shapes[x.shape].spare; memcpy(home(x), rec.data(), rec.size()); (two ? E.second_written : E.host_written) += rec.size(); }
        }
        return x.v < 0 || ok(cudaMemcpy((void *)where(x), rec.data(), rec.size(), cudaMemcpyHostToDevice), "expert");
    }) || !W.end()) return false;
#ifdef DS4_WIN_CARD
    if (E.host) win_pinned = ds4_win_pin_start(E.host, E.host_bytes, "experts");
    if (E.second) win_second_pinned = ds4_win_pin_start(E.second, E.second_bytes, "second copies of experts");
#else
    if (E.host && !ok(cudaHostRegister(E.host, E.host_bytes, cudaHostRegisterDefault), "pinned experts")) return false;
    if (E.second && !ok(cudaHostRegister(E.second, E.second_bytes, cudaHostRegisterDefault), "pinned experts")) return false;
#endif
    twice_all = 0; if (!E.full && !E.copies) for (const auto &s : E.shapes) twice_all += s.twice*s.bytes;
    const size_t in_memory = E.host_bytes + E.second_bytes;
    if (E.full) {
        std::vector<const char *> t((size_t)L*one, nullptr);
        for (int l : layers) { for (int e = 0; e < QX_EXPERTS; ++e) t[(size_t)l*one + e] = where(E.x[id_of(l, e)]); t[(size_t)l*one + QX_EXPERTS] = E.shared[l]; }
        if (!ok(cudaMalloc(&E.table, t.size()*sizeof t[0]), "table") || !ok(cudaMemcpy(E.table, t.data(), t.size()*sizeof t[0], cudaMemcpyHostToDevice), "table")) return false;
    }
    E.stats.vram_experts = held + (E.full ? 0 : STAGE*E.stage_one); E.stats.vram_dense = E.arena_bytes + shared; E.stats.host = in_memory; E.stats.full = E.full; E.stats.copies = E.copies;
    fprintf(stderr, "ds4: Qwen4 packed: experts %.2f GiB, %.0f %% on the card%s, %.2f GiB in memory%s; dense and shared %.2f GiB\n", total/1073741824.0, 100.0*held/total, a->profile ? "" : " (no profile)",
            in_memory/1073741824.0, E.full ? "" : E.copies ? " (all of them)" : " (one copy)", E.stats.vram_dense/1073741824.0);
    if (twice_all) fprintf(stderr, "ds4: Qwen4 packed: %.2f GiB of them are a second copy of experts of the card, which leave it without being copied back\n", twice_all/1073741824.0);
    return true;
}

// ---- Places ------------------------------------------------------------------------------------------------------------
cudaEvent_t event() { if (E.events.empty()) { cudaEvent_t e = nullptr; cudaEventCreateWithFlags(&e, cudaEventDisableTiming); return e; } const cudaEvent_t e = E.events.back(); E.events.pop_back(); return e; }
void collect(bool wait) {
    while (!E.waiting.empty()) {
        const limbo l = E.waiting.front();
        if (wait) (void)copied(cudaEventSynchronize(l.e), "expert copy"); else if (!over(l.e)) break;
        E.waiting.pop_front(); E.stage_free.push_back(l.stage); E.events.push_back(l.e); wait = false;
    }
}
void leave_stage(int s) { const cudaEvent_t e = event(); (void)copied(cudaEventRecord(e, E.st), "event"); E.waiting.push_back({s, e}); }
// The bytes of `out` are home: `in` takes its place, after everything launched so far.  Whatever reads that place comes later in the
// same stream, and a stream that failed runs nothing more.
bool settle(const swap_t &w) {
    expert &x = E.x[w.in], &y = E.x[w.out]; shape &z = E.shapes[x.shape]; const int v = y.v;
    if (!copied(cudaMemcpyAsync(place(z, v), E.stage + (size_t)w.stage*E.stage_one, z.bytes, cudaMemcpyDeviceToDevice, E.st), "swap")) return false;
    if (w.home >= 0) y.h = w.home;
    y.v = -1; x.v = v; x.stage = -1; z.owner[v] = w.in; z.score[v] = x.score; ++E.stats.swaps;
    ++E.held[w.in/QX_EXPERTS]; E.low[w.in/QX_EXPERTS].known = false;
    leave_stage(w.stage);
    return !E.lost && (E.placed || copied(cudaEventCreateWithFlags(&E.placed, cudaEventDisableTiming), "event")) && copied(cudaEventRecord(E.placed, E.st), "event");
}
bool settle_ready(bool wait) {
    for (size_t i = 0; i < E.swaps.size();) {
        const swap_t w = E.swaps[i];
        if (wait) (void)copied(cudaEventSynchronize(w.e), "expert back"); else if (!over(w.e)) { ++i; continue; }
        if (E.lost) return false;                             // home may not have all the bytes of `out`
        E.events.push_back(w.e); E.swaps.erase(E.swaps.begin() + i);
        if (!settle(w)) return false;
    }
    return true;
}
void forget_lowest() { for (auto &m : E.low) m.known = false; }      // after places changed hands by the dozen
void touch(int id, float by) {
    expert &x = E.x[id]; x.score += by*E.inc; x.seen += by;
    if (x.v < 0 || E.shapes[x.shape].score[x.v] >= 1e30f) return;
    E.shapes[x.shape].score[x.v] = x.score;
    if (lowest &m = E.low[id/QX_EXPERTS]; m.v == x.v) m.known = false;     // scores only grow: the lowest of a layer changes when it is the one that grew
}
void age(double passes) {
    E.passes += passes;
    const double grown = E.inc*pow(1.0/KEEP, std::min(passes, 1e4));
    if (grown < 1e15) { E.inc = (float)grown; return; }
    const float f = (float)(1.0/grown); E.inc = 1;                     // before the product: it would not fit a float
    for (auto &x : E.x) x.score *= f;
    for (auto &s : E.shapes) for (auto &v : s.score) if (v < 1e30f) v *= f;
    forget_lowest();
}
// The place to give to an expert of layer `l`: a layer down to its quota only gives to itself.
int weakest(const shape &z, int l) {
    int b = -1; float s = 1e30f; const int shape = (int)(&z - E.shapes.data());
    for (int o = 0; o < E.layers; ++o) {
        if (!E.up_type[o] || E.x[id_of(o, 0)].shape != shape || (o != l && E.held[o] <= E.quota)) continue;
        lowest &m = E.low[o];
        if (!m.known) {
            m = {true, 1e30f, -1};
            for (int e = 0; e < QX_EXPERTS; ++e) { const int v = E.x[id_of(o, e)].v; if (v >= 0 && (z.score[v] < m.score || (z.score[v] == m.score && m.v >= 0 && v < m.v))) { m.score = z.score[v]; m.v = v; } }
        }
        if (m.v >= 0 && (m.score < s || (m.score == s && m.v < b))) { s = m.score; b = m.v; }
    }
    return b;
}
// Reading layer by layer: while the others work on a layer, the stage already receives absent experts of the next one, which a few
// thousand tokens nearly all use.  `n` of them, by halves of the stage from `half` on; -1 as layer: the stage was used for something else.
struct { int layer = -1, n = 0, half = 0, step = STAGE/2, id[2*STAGE]; cudaEvent_t ready[2] = {}; } P;
void forget_ahead() { for (int g = 0; P.layer >= 0 && g*P.step < P.n; ++g) E.events.push_back(P.ready[g]); P.layer = -1; }
// Copies an expert to the stage; -1 when the stage is full.
int bring_in(int id) {
    if (E.stage_free.empty()) return -1;
    forget_ahead();
    const int s = E.stage_free.back(); expert &x = E.x[id];
    if (!ok(cudaMemcpyAsync(E.stage + (size_t)s*E.stage_one, home(x), E.shapes[x.shape].bytes, cudaMemcpyHostToDevice, E.in), "expert copy")) return -1;
    E.stage_free.pop_back(); x.stage = s; E.stats.bytes_in += E.shapes[x.shape].bytes;
    return s;
}
// After the launch that used it: does this expert stay?
bool keep_or_leave(int id, cudaEvent_t arrived, int times) {
    expert &x = E.x[id]; shape &z = E.shapes[x.shape]; const int s = x.stage, v = weakest(z, id/QX_EXPERTS);
    const bool once = ADMIT2 > 0 && times < 2 && E.passes - x.missed > ADMIT2;
    x.missed = E.passes;
    if (v < 0 || once || x.score <= (times > 1 ? 1.10f : 1.25f)*z.score[v] || E.swaps.size() >= FLIGHT) { x.stage = -1; leave_stage(s); return true; }
    const int out = z.owner[v]; swap_t w = {id, out, s, -1, nullptr};
    z.score[v] = 2e30f; --E.held[out/QX_EXPERTS]; E.low[out/QX_EXPERTS].known = false;      // nobody else takes it
    if (E.copies || E.x[out].h >= 0) return settle(w);       // memory has it: the newcomer keeps its copy too
    // Its bytes go to the second copy of the most used expert that has one, which will not leave soon, else where the newcomer's were.
    int from = -1; float best = x.score;
    if (z.twice) for (int i = 0; i < z.nv; ++i) if (z.owner[i] >= 0 && z.score[i] < 1e30f && z.score[i] > best && E.x[z.owner[i]].h >= 0) { best = z.score[i]; from = z.owner[i]; }
    expert &gives = from >= 0 ? E.x[from] : x;
    w.home = gives.h; w.e = event();
    if ((E.placed && !copied(cudaStreamWaitEvent(E.out, E.placed, 0), "wait")) || !copied(cudaStreamWaitEvent(E.out, arrived, 0), "wait") || !copied(cudaMemcpyAsync(home(gives), place(z, v), z.bytes, cudaMemcpyDeviceToHost, E.out), "expert back") || !copied(cudaEventRecord(w.e, E.out), "event")) return false;
    gives.h = -1; E.stats.bytes_out += z.bytes; E.swaps.push_back(w);
    return true;
}

#ifdef __HIP_PLATFORM_AMD__
#include "../../rocm/qx_amd.cuh"
#endif
// ---- Launches ------------------------------------------------------------------------------------------------------------
#define QX_TYPES(X) X(M5R_IQ1_M) X(M5R_IQ2_XXS) X(M5R_IQ2_XS) X(M5R_IQ2_S) X(M5R_IQ3_XXS) X(M5R_IQ3_S) X(M5R_Q4_K)
template <int NC, bool VAL> bool products(int l, const xjobs &J, int jobs, bool shared, float *part) {
    static const xjobs none = {};
    const xjobs &v = VAL ? J : none;
#ifdef __HIP_PLATFORM_AMD__
    const int parts = shared;
#else
    const int parts = shared && NC == 1 && SPLIT ? 2 : shared;            // one token: the shared expert in two blocks where the others have one
#endif
    switch (E.up_type[l]) {
#ifdef __HIP_PLATFORM_AMD__
#define X(t) case t: glu_launch<t, NC, VAL>(v, E.J, jobs, parts, E.xq, E.xs, E.h, E.hs, E.st); break;
#else
#define X(t) case t: glu<t, NC, VAL><<<dim3(QX_FF/32, jobs + (parts == 2)), 256, 0, E.st>>>(v, E.J, parts, E.xq, E.xs, E.h, E.hs, E.halves, E.ended); break;
#endif
    QX_TYPES(X)
#undef X
    default: return false;
    }
    const int64_t skip = 2*(int64_t)glu_size(E.up_type[l]);
    switch (E.down_type[l]) {
#ifdef __HIP_PLATFORM_AMD__
#define X(t) case t: down_launch<t, NC, VAL>(v, E.J, jobs, shared, skip, E.h, E.hs, part, E.st); break;
#else
#define X(t) case t: down<t, NC, VAL><<<dim3(QX_WIDTH/128, jobs), 256, 0, E.st>>>(v, E.J, shared, skip, E.h, E.hs, part); break;
#endif
    QX_TYPES(X)
#undef X
    default: return false;
    }
    return ok(cudaGetLastError(), "experts");
}
bool products_of(int l, const xjobs &J, bool shared, float *part, int T) { return T == 1 ? products<1, true>(l, J, J.n, shared, part) : products<4, true>(l, J, J.n, shared, part); }

// The launches before the choices are known: the same ones for every layer and every pass.
int front(const float *x, const int *sel, int T) {
    int8_t *q = nullptr; float2 *s = nullptr;
    if (m5iq_made(x, T, QX_WIDTH) != IQ_MIXED) { m5iq_make(IQ_MIXED, x, T, QX_WIDTH, &q, &s); quantize<<<(T*QX_WIDTH/4 + 255)/256, 256, 0, E.st>>>(x, E.xq, E.xs, T*QX_WIDTH/4); }      // E.xq is that place
    if (!E.full) tell<<<1, 64, 0, E.st>>>(sel, E.told + 16, E.told, E.count, T*QX_USED);
    return ok(cudaGetLastError(), "router");
}
int back(int l, float *part, const int *sel, int T) {
    if (E.full) {
        list_jobs<<<1, 64, 0, E.st>>>(sel, E.table + (size_t)l*(QX_EXPERTS + 1), E.J, T);
        static const xjobs none = {};
        return T == 1 ? products<1, false>(l, none, QX_USED + 1, true, part) : products<4, false>(l, none, T*QX_USED + 1, true, part);
    }
    const int n = T*QX_USED, seq = ++E.seq;
    if (l == 0) age(1);
    collect(false);
    const double before = now();
#ifdef DS4_WIN_CARD
    ds4_win_flush(E.in); ds4_win_flush(E.st);               // nobody else would send the router off
#endif
    for (uint64_t spins = 0; __atomic_load_n(E.told, __ATOMIC_ACQUIRE) != seq; ++spins) { __builtin_ia32_pause(); if (spins > 200000000) { if (!copied(cudaDeviceSynchronize(), "router") || E.told[0] != seq) return 0; break; } }
    E.stats.waited += now() - before;
    if (!settle_ready(false)) return 0;
    struct use { int id, cnt, pair[QX_ROWS]; } u[QX_ROWS*QX_USED]; int nu = 0;
    short seen[QX_EXPERTS]; memset(seen, -1, sizeof seen);
    for (int i = 0; i < n; ++i) {
        const int e = E.told[16 + i];
        if (e < 0 || e >= QX_EXPERTS) { fprintf(stderr, "ds4: Qwen4 packed: router chose %d\n", e); return 0; }
        if (seen[e] < 0) { seen[e] = (short)nu; u[nu].id = id_of(l, e); u[nu++].cnt = 0; }
        use &a = u[seen[e]]; a.pair[a.cnt++] = i/QX_USED*QX_SLOTS + i%QX_USED;
    }
    xjobs J; J.n = 1; int at = T;
    J.j[0] = {E.shared[l], T, 0};
    for (int t = 0; t < T; ++t) J.col[t] = t*QX_SLOTS + QX_USED;
    const auto add = [&](const use &a) { J.j[J.n++] = {where(E.x[a.id]), a.cnt, at}; for (int k = 0; k < a.cnt; ++k) J.col[at++] = a.pair[k]; };
    int miss[QX_ROWS*QX_USED], nm = 0;
    for (int i = 0; i < nu; ++i) { touch(u[i].id, 1); if (where(E.x[u[i].id])) add(u[i]); else miss[nm++] = i; }
    E.stats.uses += nu; E.stats.hits += nu - nm; E.stats.asked += n; E.stats.found += n;
    for (int i = 0; i < nm; ++i) E.stats.found -= u[miss[i]].cnt;
    if (!nm) return products_of(l, J, true, part, T);
    // the copies first, they are the slow part; then what is there already
    for (int i = 0; i < nm;) {
        int k = i; cudaEvent_t two = nullptr;                // with 3 of them or more, the first two are computed while the others come
        while (k < nm && bring_in(u[miss[k]].id) >= 0) if (++k == i + 2 && WAVES && nm - i >= 3) { two = event(); TRY(cudaEventRecord(two, E.in)); }
        if (k == i) { if (E.waiting.empty() && !settle_ready(true)) return 0; if (E.waiting.empty()) { fprintf(stderr, "ds4: Qwen4 packed: no place for an expert\n"); return 0; } collect(true); continue; }
        const cudaEvent_t e = event(); TRY(cudaEventRecord(e, E.in));
        if (i == 0 && !products_of(l, J, true, part, T)) return 0;
        for (int a = i, b; a < k; a = b) {
            b = two && a == i ? i + 2 : k;
            TRY(cudaStreamWaitEvent(E.st, b < k ? two : e, 0));
            J.n = 0; at = 0;
            for (int m = a; m < b; ++m) add(u[miss[m]]);
            if (!products_of(l, J, false, part, T)) return 0;
        }
        for (int m = i; m < k; ++m) if (!keep_or_leave(u[miss[m]].id, e, u[miss[m]].cnt)) return 0;       // the same choices, in the same order, as with one wave
        E.events.push_back(e);                               // a wait already queued keeps its meaning when the event is recorded again
        if (two) E.events.push_back(two);
        i = k;
    }
    return 1;
}

int few(int l, float *part, const float *x, const int *sel, int T) { return front(x, sel, T) && back(l, part, sel, T); }

template <int TY, int UP> void columns(batch_args a, int n, int most) {
    a.across = m5iq_goes_across();
    if (most <= 32) batch_best<TY, 1, UP>(a, n, most + 7, E.st);
    else if (most <= m5iq_wide_from()) batch_best<TY, 2, UP>(a, n, most + 7, E.st);
    else batch_best<TY, 4, UP>(a, n, most + 7, E.st);
}
#define QX_BATCH_TYPES(X) QX_TYPES(X) X(M5R_Q8_0)
// sum: the results are added there, times `weight` or the sigmoid of `gate`, instead of being written to `part`
bool many_products(int ut, int dt, const char *const *addr, const int *bounds, const int *dst, int total, int n, int most, float *part,
                   long long *sum = nullptr, const float *weight = nullptr, const float *gate = nullptr) {
    batch_args a = {}; a.addr = addr; a.bounds = bounds; a.n = total; a.glu = glu_size(ut); a.q = E.pq; a.s = E.ps; a.cols = QX_WIDTH; a.rows = QX_FF; a.out8 = E.ph; a.outs = E.phs;
    batch_args b = {}; b.addr = addr; b.off = 2*glu_size(ut); b.bounds = bounds; b.n = total; b.dst = dst; b.q = E.ph; b.s = E.phs; b.cols = QX_FF; b.rows = QX_WIDTH; b.out = part; b.sum = sum; b.weight = weight; b.gate = gate;
    switch (ut) {
#define X(t) case t: columns<t, 2>(a, n, most); break;
    QX_BATCH_TYPES(X)
#undef X
    default: return false;
    }
    switch (dt) {
#define X(t) case t: if (sum) columns<t, -1>(b, n, most); else columns<t, 0>(b, n, most); break;
    QX_BATCH_TYPES(X)
#undef X
    default: return false;
    }
    return ok(cudaGetLastError(), "prompt experts");
}
int many(int l, float *part, const float *x, const int *sel, int T) {
    if (T > E.max_tokens) { fprintf(stderr, "ds4: Qwen4 packed: %d tokens, scratch for %d\n", T, E.max_tokens); return 0; }
    if (E.borrows && T > E.borrowed) { fprintf(stderr, "ds4: Qwen4 packed: no place lent for the activations of %d tokens\n", T); return 0; }
    const int n = T*QX_USED, total = n + T; int *const p = E.plists;
    quantize<<<(unsigned)(((size_t)T*QX_WIDTH/4 + 255)/256), 256, 0, E.st>>>(x, E.tq, E.ts, T*QX_WIDTH/4);
    TRY(cudaMemcpyAsync(p, sel, n*4, cudaMemcpyDeviceToHost, E.st));
    WAIT(cudaStreamSynchronize(E.st));                        // everything before is over: the lists of the former layer too
    // a chunk of a prompt counts for PROMPT passes, whatever its length: it must not wipe what the answers taught
    const double weight = std::min((double)T, PROMPT);
    if (l == 0) { age(weight); E.seq = __atomic_load_n(E.told, __ATOMIC_ACQUIRE); }
    if (!settle_ready(true)) return 0;                       // a swap under way would change who is there below
    while (!E.waiting.empty()) collect(true);
    int count[QX_EXPERTS] = {}, order[QX_EXPERTS], ne = 0;
    for (int i = 0; i < n; ++i) { if (p[i] < 0 || p[i] >= QX_EXPERTS) { fprintf(stderr, "ds4: Qwen4 packed: router chose %d\n", p[i]); return 0; } ++count[p[i]]; }
    for (int e = 0; e < QX_EXPERTS; ++e) if (count[e]) { order[ne++] = e; if (!E.full) touch(id_of(l, e), (float)(count[e]*weight/T)); }
    const auto there = [&](int e) { return where(E.x[id_of(l, e)]) != nullptr; };
    std::sort(order, order + ne, [&](int a, int b) { const bool x = there(a), y = there(b); return x != y ? x : count[a] != count[b] ? count[a] > count[b] : a < b; });
    int hits = 0; while (hits < ne && there(order[hits])) ++hits;
    E.stats.uses += ne; E.stats.hits += hits; E.stats.asked += n;
    for (int i = 0; i < hits; ++i) E.stats.found += count[order[i]];
    // lists on the card: bounds, sources, destinations, addresses.  The shared expert is the last one.
    int *const bounds = p + n, *const src = bounds + QX_EXPERTS + 2, *const dst = src + total; const char **const addr = (const char **)(((uintptr_t)(dst + total) + 7) & ~(uintptr_t)7);
    int first[QX_EXPERTS], at = 0;
    for (int i = 0; i < ne; ++i) { bounds[i] = at; first[order[i]] = at; at += count[order[i]]; }
    bounds[ne] = at; bounds[ne + 1] = at + T;
    for (int i = 0; i < n; ++i) { const int k = first[p[i]]++; src[k] = i/QX_USED; dst[k] = i/QX_USED*QX_SLOTS + i%QX_USED; }
    for (int t = 0; t < T; ++t) { src[n + t] = t; dst[n + t] = t*QX_SLOTS + QX_USED; }
    // the misses go through the stage by halves: their places are chosen here, so that the addresses leave with the lists
    if (hits < ne) {
        forget_ahead();
        if (E.stage_free.size() != STAGE) { fprintf(stderr, "ds4: Qwen4 packed: %zu of %d places of the stage are free\n", E.stage_free.size(), (int)STAGE); return 0; }
    }
    for (int i = 0; i < ne; ++i) addr[i] = i < hits ? where(E.x[id_of(l, order[i])]) : E.stage + (size_t)((i - hits) % STAGE)*E.stage_one;
    addr[ne] = E.shared[l];
    const size_t bytes = (char *)(addr + ne + 1) - (char *)bounds;
    TRY(cudaMemcpyAsync(E.lists, bounds, bytes, cudaMemcpyHostToDevice, E.st));
    const auto dev = [&](const void *q) { return (const char *)E.lists + ((const char *)q - (const char *)bounds); };
    const int *const db = (const int *)dev(bounds), *const dd = (const int *)dev(dst); const char *const *const da = (const char *const *)dev(addr);
    gather_tiled<<<dim3(1, total), 256, 0, E.st>>>(E.tq, E.ts, (const int *)dev(src), E.pq, E.ps, QX_WIDTH);
    const int ut = E.up_type[l], dt = E.down_type[l];
    if (!many_products(M5R_Q8_0, M5R_Q8_0, da + ne, db + ne, dd, total, 1, T, part)) return 0;
    const auto run = [&](int a, int b) {                     // experts a .. b - 1, by decreasing number of columns
        while (a < b) {
            const int most = count[order[a]]; int k = a + 1;
            while (k < b && (count[order[k]] > 24 ? 2*count[order[k]] >= most : most <= 32)) ++k;
            if (!many_products(ut, dt, da + a, db + a, dd, total, k - a, most, part)) return false;
            a = k;
        }
        return true;
    };
    if (!run(0, hits)) return 0;
    cudaEvent_t used[2] = {event(), event()}; bool had[2] = {false, false};
    for (int i = hits, half = 0; i < ne; half ^= 1) {
        const int k = std::min(ne, i + STAGE/2); const cudaEvent_t e = event();
        if (had[half]) TRY(cudaStreamWaitEvent(E.in, used[half], 0));
        for (int m = i; m < k; ++m) { const expert &y = E.x[id_of(l, order[m])]; const size_t b = E.shapes[y.shape].bytes; TRY(cudaMemcpyAsync((void *)addr[m], home(y), b, cudaMemcpyHostToDevice, E.in)); E.stats.bytes_in += b; }
        TRY(cudaEventRecord(e, E.in)); TRY(cudaStreamWaitEvent(E.st, e, 0));
        if (!run(i, k)) return 0;
        TRY(cudaEventRecord(used[half], E.st)); had[half] = true; E.events.push_back(e);
        i = k;
    }
    if (had[0]) WAIT(cudaEventSynchronize(used[0]));            // the stage is free again
    if (had[1]) WAIT(cudaEventSynchronize(used[1]));
    E.events.push_back(used[0]); E.events.push_back(used[1]);
    return 1;
}

// ---- A prompt layer by layer ------------------------------------------------------------------------------------------------
// Up to `major` tokens of a layer at once, more than the scratch of `many` holds: their pairs (token, expert) go through it by
// runs of at most E.max_pairs, and an absent expert comes once, whatever the runs its pairs are cut in.  Results are added in
// integers (batch, UP = -1): which experts were there, and how the pairs were cut, does not change a bit.
enum { SEGMENTS = 1024 };                                    // experts, or parts of experts, of a layer
struct piece { int lo, pairs, seg, n; };                     // a run: its first pair, how many, its first segment and theirs
// The shared expert does not wait for the choices: its lists, the same for every layer, lie after those of the others, and the
// card has it to compute while the choices come over and the host cuts the runs.
struct alone_at { size_t src, dst, bounds, addr, words; };    // in ints; bounds: 0, pairs of the first run, 0, pairs of the last
alone_at alone_lists(int S) {
    alone_at a; a.src = 2*(size_t)S*QX_SLOTS + 4*SEGMENTS + 2; a.dst = a.src + S; a.bounds = a.dst + S; a.addr = (a.bounds + 4 + 1)/2*2; a.words = a.addr + 2*QX_LAYERS;
    return a;
}
bool alone_make(int T) {                                     // called with the stream empty
    if (E.alone == T) return true;
    const alone_at a = alone_lists(E.major); int *const h = E.mplists;
    for (int t = 0; t < T; ++t) { h[a.src + t] = t; h[a.dst + t] = t*QX_SLOTS + QX_USED; }
    h[a.bounds] = h[a.bounds + 2] = 0; h[a.bounds + 1] = E.max_pairs; h[a.bounds + 3] = T % E.max_pairs;
    for (int l = 0; l < E.layers; ++l) ((const char **)(h + a.addr))[l] = E.shared[l];
    E.alone = 0;
    if (!ok(cudaMemcpy(E.mlists + a.src, h + a.src, (a.words - a.src)*4, cudaMemcpyHostToDevice), "lists")) return false;
    E.alone = T;
    return true;
}
int major(int l, long long *sum, const char *near, int room, const int *sel, const float *weight, const float *gate, int T, bool last) {
    if (T > E.major || T > room) { fprintf(stderr, "ds4: Qwen4 packed: %d tokens of a layer, room for %d\n", T, std::min(room, E.major)); return 0; }
    const int n = T*QX_USED; int *const p = E.mplists + alone_lists(E.major).words;
    const auto gather = [&](const int *from, int pairs) {
        gather_tiled<<<dim3(1, pairs), 256, 0, E.st>>>((const int8_t *)near, (const float2 *)(near + (size_t)room*QX_WIDTH), from, E.pq, E.ps, QX_WIDTH);
    };
    if (E.alone != T) { WAIT(cudaStreamSynchronize(E.st)); if (!alone_make(T)) return 0; }
    const cudaEvent_t chosen = event();
    TRY(cudaMemcpyAsync(p, sel, (size_t)n*4, cudaMemcpyDeviceToHost, E.st));
    TRY(cudaEventRecord(chosen, E.st));
    TRY(cudaMemsetAsync(sum, 0, (size_t)T*QX_WIDTH*sizeof(long long), E.st));
    {
        const alone_at a = alone_lists(E.major);
        for (int at = 0; at < T; at += E.max_pairs) {
            const int k = std::min(T - at, E.max_pairs);
            gather(E.mlists + a.src + at, k);
            if (!many_products(M5R_Q8_0, M5R_Q8_0, (const char *const *)(E.mlists + a.addr) + l, E.mlists + a.bounds + (k == E.max_pairs ? 0 : 2), E.mlists + a.dst + at, k, 1, k, nullptr, sum, weight, gate)) return 0;
        }
    }
    WAIT(cudaEventSynchronize(chosen));                       // the former layer is over: its lists and the stage are free
    E.events.push_back(chosen);
    const double w = std::min((double)T, PROMPT);            // as a chunk of `many`
    if (!E.full) {
        if (l == 0) { age(w); E.seq = __atomic_load_n(E.told, __ATOMIC_ACQUIRE); }
        if (!settle_ready(true)) return 0;
        while (!E.waiting.empty()) collect(true);
    }
    enum { NOBODY = QX_EXPERTS };                             // a place of the stage filled for nothing
    const int PLACES = E.away && E.stage2 ? 2*STAGE : STAGE, HALF = PLACES/2;
    const auto spot = [&](int i) { return i < STAGE ? E.stage + (size_t)i*E.stage_one : E.stage2 + (size_t)(i - STAGE)*E.stage_one; };
    int count[QX_EXPERTS + 1] = {}, order[QX_EXPERTS + 2*STAGE], first[QX_EXPERTS + 1], ne = 0, hits = 0, at = 0;
    for (int i = 0; i < n; ++i) { if (p[i] < 0 || p[i] >= QX_EXPERTS) { fprintf(stderr, "ds4: Qwen4 packed: router chose %d\n", p[i]); return 0; } ++count[p[i]]; }
    for (int e = 0; e < QX_EXPERTS; ++e) if (count[e]) { order[ne++] = e; if (!E.full) touch(id_of(l, e), (float)(count[e]*w/T)); }
    const auto there = [&](int e) { return where(E.x[id_of(l, e)]) != nullptr; };
    std::sort(order, order + ne, [&](int a, int b) { const bool x = there(a), y = there(b); return x != y ? x : count[a] != count[b] ? count[a] > count[b] : a < b; });
    while (hits < ne && there(order[hits])) ++hits;
    E.stats.uses += ne; E.stats.hits += hits; E.stats.asked += n;
    for (int i = 0; i < hits; ++i) E.stats.found += count[order[i]];
    int came = 0, half0 = 0;                                 // the absent ones already in the stage, or on their way, come first and in the order they have there
    if (P.layer == l && P.step == HALF) {
        int rest[QX_EXPERTS], nr = 0; bool early[QX_EXPERTS] = {};
        for (int i = 0; i < P.n; ++i) if (count[P.id[i]] && !there(P.id[i])) early[P.id[i]] = true;
        for (int i = hits; i < ne; ++i) if (!early[order[i]]) rest[nr++] = order[i];
        ne = hits; came = P.n; half0 = P.half;
        for (int i = 0; i < P.n; ++i) order[ne++] = early[P.id[i]] ? P.id[i] : NOBODY;
        while (nr && (ne - hits) % HALF) order[ne++] = NOBODY;
        for (int i = 0; i < nr; ++i) order[ne++] = rest[i];
        P.layer = -1;                                        // its events are now those of the first groups
    } else forget_ahead();
    if (hits < ne && E.stage_free.size() != STAGE) { fprintf(stderr, "ds4: Qwen4 packed: %zu of %d places of the stage are free\n", E.stage_free.size(), (int)STAGE); return 0; }
    // the pairs by expert, then the runs
    int *const src = E.mplists, *const dst = src + n, *const bounds = dst + n; const char **const addr = (const char **)(((uintptr_t)(bounds + 2*SEGMENTS) + 7) & ~(uintptr_t)7);
    for (int i = 0; i < ne; ++i) { first[order[i]] = at; at += count[order[i]]; }
    for (int i = 0; i < n; ++i) { const int k = first[p[i]]++; src[k] = i/QX_USED; dst[k] = i/QX_USED*QX_SLOTS + i%QX_USED; }
    const auto slot = [&](int i) { return spot((i - hits + half0*HALF) % PLACES); };
    std::vector<piece> runs; int segments = 0;               // run r has its bounds from seg + r on: one more than it has segments
    const auto cut = [&](int a, int b, int pair) {           // experts a .. b - 1, their pairs from `pair` on
        for (int i = a, fill = E.max_pairs; i < b; ++i) for (int left = count[order[i]]; left;) {
            if (fill == E.max_pairs) { runs.push_back({pair, 0, segments, 0}); fill = 0; }
            if (segments + (int)runs.size() >= 2*SEGMENTS - 1 || segments >= SEGMENTS) return false;
            piece &r = runs.back(); const int k = std::min(left, E.max_pairs - fill), b0 = r.seg + (int)runs.size() - 1 + r.n;
            addr[segments++] = i < hits ? where(E.x[id_of(l, order[i])]) : slot(i);
            bounds[b0] = fill; fill += k; bounds[b0 + 1] = fill; ++r.n; r.pairs = fill; left -= k; pair += k;
        }
        return true;
    };
    const auto pairs_before = [&](int i) { int k = 0; for (int j = 0; j < i; ++j) k += count[order[j]]; return k; };
    enum { GROUPS = (QX_EXPERTS + 2*STAGE)/(STAGE/2) + 1 };
    const int groups = (ne - hits + HALF - 1)/HALF; int from[GROUPS + 2];       // runs of those there, of each half of the stage
    from[0] = 0; bool good = cut(0, hits, 0);
    for (int g = 0; g < groups; ++g) { from[1 + g] = (int)runs.size(); const int a = hits + g*HALF; good = good && cut(a, std::min(ne, a + HALF), pairs_before(a)); }
    from[1 + groups] = (int)runs.size();
    if (!good) { fprintf(stderr, "ds4: Qwen4 packed: the pairs of a layer are cut in more than %d parts\n", (int)SEGMENTS); return 0; }
    TRY(cudaMemcpyAsync(E.mlists, src, (size_t)((char *)(addr + segments) - (char *)src), cudaMemcpyHostToDevice, E.st));
    const auto dev = [&](const void *q) { return (const char *)E.mlists + ((const char *)q - (const char *)src); };
    cudaEvent_t ready[GROUPS] = {}, used[2] = {event(), event()};
    const auto bring = [&](int g) {
        if (g >= groups) return true;
        if (g*HALF < came) { ready[g] = P.ready[g]; return true; }
        if (g >= 2 && !ok(cudaStreamWaitEvent(E.in, used[g & 1], 0), "wait")) return false;
        for (int i = hits + g*HALF; i < std::min(ne, hits + (g + 1)*HALF); ++i) {
            if (order[i] == NOBODY) continue;
            const expert &y = E.x[id_of(l, order[i])]; const size_t b = E.shapes[y.shape].bytes;
            if (!ok(cudaMemcpyAsync(slot(i), home(y), b, cudaMemcpyHostToDevice, E.in), "expert copy")) return false;
            E.stats.bytes_in += b;
        }
        ready[g] = event();
        return ok(cudaEventRecord(ready[g], E.in), "event");
    };
    const auto launch = [&](int a, int b) {
        for (int k = a; k < b; ++k) {
            const piece &r = runs[k]; const int *const hb = bounds + r.seg + k;
            const int *const db = (const int *)dev(hb), *const dd = (const int *)dev(dst) + r.lo; const char *const *const da = (const char *const *)dev(addr + r.seg);
            gather((const int *)dev(src) + r.lo, r.pairs);
            for (int i = 0; i < r.n;) {                      // about as many columns each; a part of an expert may be smaller than the next
                int most = hb[i + 1] - hb[i], j = i + 1;
                for (; j < r.n; ++j) { const int c = hb[j + 1] - hb[j]; if (c > 24 ? 2*c < most : most > 32) break; most = std::max(most, c); }
                if (!many_products(E.up_type[l], E.down_type[l], da + i, db + i, dd, r.pairs, j - i, most, nullptr, sum, weight, gate)) return false;
                i = j;
            }
        }
        return true;
    };
    if (!bring(0) || !bring(1) || !launch(from[0], from[1])) return 0;
    for (int g = 0; g < groups; ++g) {
        TRY(cudaStreamWaitEvent(E.st, ready[g], 0));
        if (!launch(from[1 + g], from[2 + g])) return 0;
        TRY(cudaEventRecord(used[g & 1], E.st));
        if (!bring(g + 2)) return 0;
        E.events.push_back(ready[g]);
    }
    if (last) WAIT(cudaStreamSynchronize(E.st));              // whoever comes next finds the stage free
    else if (AHEAD && T >= 1024 && l + 1 < E.layers && E.up_type[l + 1] && E.stage_free.size() == STAGE) {
        std::vector<int> away;
        for (int e = 0; e < QX_EXPERTS; ++e) if (!where(E.x[id_of(l + 1, e)])) away.push_back(e);
        std::stable_sort(away.begin(), away.end(), [&](int a, int b) { return E.x[id_of(l + 1, a)].score > E.x[id_of(l + 1, b)].score; });
        P.n = std::min((int)away.size(), PLACES); P.step = HALF; P.half = (groups + half0) & 1;            // the half that is free first
        for (int g = 0; g*HALF < P.n; ++g) {
            const int half = (P.half + g) & 1;
            TRY(cudaStreamWaitEvent(E.in, used[(half + half0) & 1], 0));             // `used` goes by groups, and the first group had the half half0
            for (int i = g*HALF; i < std::min(P.n, (g + 1)*HALF); ++i) {
                const expert &y = E.x[id_of(l + 1, away[i])]; const size_t b = E.shapes[y.shape].bytes; P.id[i] = away[i];
                TRY(cudaMemcpyAsync(spot(half*HALF + i % HALF), home(y), b, cudaMemcpyHostToDevice, E.in));
                E.stats.bytes_in += b;
            }
            P.ready[g] = event(); TRY(cudaEventRecord(P.ready[g], E.in));
        }
        if (P.n) P.layer = l + 1;
    }
    E.events.push_back(used[0]); E.events.push_back(used[1]);
    return 1;
}
}  // namespace

extern "C" {
int qx_active(void) { return E.on; }
void qx_set_stream(void *s) { E.st = (cudaStream_t)s; }
int qx_open(const qx_open_args *a) {
    if (!E.shapes.empty()) { fprintf(stderr, "ds4: Qwen4 packed: the experts were opened once in this process, a second time needs a new one\n"); return 0; }
    const double t = now();
    E.map = a->map; E.layers = a->n_layers;
    m5iq_wide((int)number("DS4_QWEN4_WIDE", 0, 0, 1 << 20));   // prompts: products of more columns than that, 128 a block
    m5iq_across((int)number("DS4_QWEN4_ACROSS", 1, 0, 1));     // and the blocks that read the same weights run together
    m5iq_deep((int)number("DS4_QWEN4_DEEP", 2*processors(), 0, 1 << 20)); // and take 64 rows when there are that many of them; 0: never
    m5iq_half((int)number("DS4_QWEN4_HALF", 1, 0, 1));         // prompts: the BF16 matrices in halves on the tensor cores.  0: by the older kernel
    if (a->n_layers > QX_LAYERS) return 0;
    TRY(cudaStreamCreateWithFlags(&E.in, cudaStreamNonBlocking)); TRY(cudaStreamCreateWithFlags(&E.out, cudaStreamNonBlocking));
    const size_t pairs_b = (size_t)QX_ROWS*QX_SLOTS*QX_FF;
    if (!E.xq || !E.xs) return 0;                          // the place IQ_MIXED, given by qx_reserve
    TRY(cudaMalloc(&E.h, pairs_b)); TRY(cudaMalloc(&E.hs, pairs_b/32*sizeof(float2))); TRY(cudaMalloc(&E.J, sizeof(xjobs)));
    TRY(cudaHostAlloc(&E.told, (16 + QX_ROWS*QX_USED)*sizeof(int), cudaHostAllocMapped)); E.told[0] = 0;
    TRY(cudaMalloc(&E.halves, QX_FF/32*64*sizeof(float))); TRY(cudaMalloc(&E.ended, QX_FF/32*sizeof(int))); TRY(cudaMemset(E.ended, 0, QX_FF/32*sizeof(int)));
    TRY(cudaMalloc(&E.count, sizeof(int))); TRY(cudaMemset(E.count, 0, sizeof(int)));
    if (!load_dense(a->dense, a->n_dense, false, &E.arena, &E.arena_bytes)) return 0;
    if (a->more && !more_open(a->more_dense, a->n_more, *a->more, a->more_lend)) more_close();      // the others get its place
    if (wide_weights) m5iq_half(0);
    if (!load_experts(a)) return 0;
    E.on = true;
    fprintf(stderr, "ds4: Qwen4 packed: loaded in %.1f s\n", now() - t);
    return 1;
}
uint64_t qx_reserve_bytes(int T) {      // what qx_reserve takes: int8 and scales of the inputs, the pairs, the lists, then the 10240 columns and the fixed places of iq.cu
    const uint64_t t = ((uint64_t)T + 7)/8*8, pairs = t*QX_SLOTS;
    return (t*(QX_WIDTH + 10240) + pairs*(QX_WIDTH + QX_FF))*5/4 + 4*(t*QX_USED + 2*pairs) + (1u << 20);
}
// tq ts pq ps ph phs one after the other from p, for T tokens: where they end
static size_t pairs_at(char *p, int T) {
    const size_t t = ((size_t)T + 7)/8*8, cols = (t*QX_SLOTS + 7)/8*8; size_t at = 0;
    const auto take = [&](auto *&to, size_t n) { if (p) to = (std::remove_reference_t<decltype(to)>)(p + at); at += (n + 255)/256*256; };
    take(E.tq, t*QX_WIDTH); take(E.ts, t*QX_WIDTH/32*sizeof(float2));
    take(E.pq, cols*QX_WIDTH); take(E.ps, cols*QX_WIDTH/32*sizeof(float2));
    take(E.ph, cols*QX_FF); take(E.phs, cols*QX_FF/32*sizeof(float2));
    return at;
}
uint64_t qx_pairs_bytes(int T) { const uint64_t t = ((uint64_t)T + 7)/8*8; return (t*QX_WIDTH + t*QX_SLOTS*(QX_WIDTH + QX_FF))*5/4; }
void qx_share(void *p, uint64_t bytes) {
    if (!E.borrows) return;
    E.borrowed = 0;                                           // the most tokens the place is large enough for
    if (pairs_at(nullptr, E.max_tokens) <= bytes) { pairs_at((char *)p, E.max_tokens); E.borrowed = E.max_tokens; }
    else for (int T = E.max_tokens/8*8; T > 0; T -= 8) if (pairs_at(nullptr, T) <= bytes) { pairs_at((char *)p, T); E.borrowed = T; break; }
}
static int reserve(int T, bool shared);
int qx_reserve_shared(int T) { return reserve(T, true); }
int qx_reserve(int T) { return reserve(T, false); }
static int reserve(int T, bool shared) {
    if (T <= E.max_tokens) return 1;
    if (E.max_tokens) { fprintf(stderr, "ds4: Qwen4 packed: prompts of %d tokens after %d\n", T, E.max_tokens); return 0; }
    const size_t t = ((size_t)T + 7)/8*8, cols = (t*QX_SLOTS + 7)/8*8, words = t*QX_USED + QX_EXPERTS + 2 + 2*cols + 2*(QX_EXPERTS + 2) + 8;
    if (!shared) {
        TRY(cudaMalloc(&E.tq, t*QX_WIDTH)); TRY(cudaMalloc(&E.ts, t*QX_WIDTH/32*sizeof(float2)));
        TRY(cudaMalloc(&E.pq, cols*QX_WIDTH)); TRY(cudaMalloc(&E.ps, cols*QX_WIDTH/32*sizeof(float2)));
        TRY(cudaMalloc(&E.ph, cols*QX_FF)); TRY(cudaMalloc(&E.phs, cols*QX_FF/32*sizeof(float2)));
    }
    E.borrows = shared;
    TRY(cudaMalloc(&E.lists, words*4)); TRY(cudaHostAlloc(&E.plists, words*4, cudaHostAllocDefault)); E.max_pairs = (int)cols;
    size_t b = 0;
    if (!m5iq_reserve(std::max(T, 16), 10240, &b)) return 0;
    cudaFree(E.xq); cudaFree(E.xs);
    m5iq_place(IQ_MIXED, &E.xq, &E.xs);                      // `mix` turns the input of the experts into int8 there
    E.max_tokens = T;
    return 1;
}
uint64_t qx_card_free(void) { size_t f = 0, all = 0; return cudaMemGetInfo(&f, &all) == cudaSuccess ? f : 0; }
int qx_major_reserve(int S) {
    if (!E.max_pairs) return 0;
    if (E.major >= S) return 1;                              // an engine opened again in the same process
    if (E.mlists) { cudaFree(E.mlists); cudaFreeHost(E.mplists); E.mlists = E.mplists = nullptr; E.major = E.alone = 0; }
    const size_t lists = alone_lists(S).words;               // sources, destinations, bounds, addresses, those of the shared expert; the host has the choices behind
    if (!ok(cudaMalloc(&E.mlists, lists*4), "lists of a layer")) { E.mlists = nullptr; return 0; }
    if (!ok(cudaHostAlloc(&E.mplists, (lists + (size_t)S*QX_USED)*4, cudaHostAllocDefault), "lists of a layer")) { cudaFree(E.mlists); E.mlists = E.mplists = nullptr; return 0; }
    E.major = S;
    return 1;
}
size_t qx_major_near(int S) { return (size_t)S*(QX_WIDTH + QX_WIDTH/32*sizeof(float2)); }
int qx_major_take(void *near, int room, const float *x, int at, int T) {
    if (at < 0 || T < 1 || at + T > room) return 0;
    quantize<<<(unsigned)(((size_t)T*QX_WIDTH/4 + 255)/256), 256, 0, E.st>>>(x, (int8_t *)near + (size_t)at*QX_WIDTH, (float2 *)((char *)near + (size_t)room*QX_WIDTH) + (size_t)at*(QX_WIDTH/32), T*QX_WIDTH/4);
    return ok(cudaGetLastError(), "prompt activations");
}
int qx_major(int l, long long *sum, const void *near, int room, const int *sel, const float *weight, const float *gate, int T, int last) {
    if (!E.on || E.lost || l < 0 || l >= E.layers || !E.up_type[l] || T < 1) return 0;
    if (E.borrows && E.borrowed < std::min(T, E.max_tokens)) { fprintf(stderr, "ds4: Qwen4 packed: no room for the columns of a layer\n"); return 0; }
    return major(l, sum, (const char *)near, room, sel, weight, gate, T, last != 0);
}
const void *qx_find(const void *map, uint64_t off, uint64_t bytes, int *packed) {
    if (packed) *packed = 0;
    if (!E.on || map != E.map) return nullptr;
    auto i = std::upper_bound(E.dense.begin(), E.dense.end(), off, [](uint64_t o, const entry &e) { return o < e.off; });
    if (i == E.dense.begin()) return nullptr;
    --i;
    if (off + bytes > i->off + i->bytes) return nullptr;
    const uint64_t d = off - i->off;
    if (!i->packed) return i->dev + d;
    if (!packed || d % (32*i->row_bytes)) return nullptr;     // records start every 32 rows, at the same bytes
    *packed = i->packed;
    return i->dev + d;
}
int qx_dense(int n, const qx_part *p, const float *x, const void *map, uint32_t T, uint32_t cols) {
    m5iq_part q[8];
    if (!E.on || n < 1 || n > 8) return -1;
    for (int i = 0; i < n; ++i) {
        // the bytes of the rows are known from the entry: ask for the first ones only
        int t; const void *w = qx_find(map, p[i].off, 1, &t);
        if (!w || !t) return -1;
        q[i] = {}; q[i].w = w; q[i].out = p[i].out; q[i].type = t - M5R_BASE; q[i].rows = (int)p[i].rows;
        if (!m5iq_known(q[i].type, (int)cols, q[i].rows)) return -1;
    }
    return T <= 16 ? m5iq_dense_rows(n, q, x, (int)T, (int)cols, E.st) : m5iq_dense(n, q, x, (int)T, (int)cols, E.st);
}
int qx_mix(float *out, const float *xn, const float *lo, const void *map, uint64_t up, uint32_t T) {
    int t; const void *w = qx_find(map, up, 1, &t);
    if (!w || t != M5R_BASE + M5R_Q8_0) return -1;
    int8_t *q = nullptr; float2 *s = nullptr;
    m5iq_make(IQ_MIXED, out, (int)T, QX_WIDTH, &q, &s);
    mix<<<dim3(QX_WIDTH/32, T), 128, 0, E.st>>>(out, xn, lo, (const char *)w, q, s);
    return ok(cudaGetLastError(), "mixer");
}
int qx_moe(int l, float *part, const float *x, const int *sel, uint32_t T) {
    if (!E.on || E.lost || l < 0 || l >= E.layers || !E.up_type[l]) return 0;
    return T <= QX_ROWS ? few(l, part, x, sel, (int)T) : many(l, part, x, sel, (int)T);
}
uint64_t qx_more_need(const qx_tensor *dense, int n_dense, const qx_layer *q) {
    if (!more_known(*q)) return 0;
    uint64_t need = (uint64_t)(QX_EXPERTS + 1)*(2*glu_size(q->gate.type) + down_size(q->down.type));
    for (int i = 0; i < n_dense; ++i) need += 512 + (dense[i].type == M5R_Q4_K && strstr(dense[i].name, "hc_") ? (uint64_t)dense[i].rows*(dense[i].cols/32*34) : dense[i].bytes);
    return need;
}
int qx_ready(void) {
    float *t = nullptr;                                    // 32 floats, their int8, their pair
    TRY(cudaMalloc(&t, 256)); TRY(cudaMemset(t, 0, 256));
    quantize<<<1, 8>>>(t, (int8_t *)(t + 32), (float2 *)(t + 48), 8);
    const cudaError_t ran = cudaDeviceSynchronize();
    TRY(cudaFree(t)); TRY(ran);
    return 1;
}
uint64_t qx_more_bytes(void) { return M.bytes; }
int qx_more_moe(float *part, const float *x, const int *sel) {
    if (!M.on || (M.away && !qx_lend_back())) return 0;
    quantize<<<(QX_WIDTH/4 + 255)/256, 256, 0, E.st>>>(x, E.xq, E.xs, QX_WIDTH/4);
    list_jobs<<<1, 64, 0, E.st>>>(sel, M.table, E.J, 1);
    static const xjobs none = {};
    return products<1, false>(MORE, none, QX_USED + 1, false, part);
}
int qx_full(void) { return E.on && E.full; }
void qx_fuse(int on) {
    static const bool wanted = [] { const char *v = getenv("DS4_QWEN4_FUSE"); return !v || !*v || atoi(v); }();
    m5iq_fuse(on && wanted && E.max_tokens);
}
int qx_moe_front(const float *x, const int *sel, uint32_t T) { return E.on && !E.lost && T <= QX_ROWS && front(x, sel, (int)T); }
int qx_moe_back(int l, float *part, uint32_t T) { return E.on && !E.lost && !E.full && l >= 0 && l < E.layers && E.up_type[l] && T <= QX_ROWS && back(l, part, nullptr, (int)T); }
int qx_resync(void) {
    if (E.lost) return 0;
    if (!E.on || E.full) return 1;
    WAIT(cudaDeviceSynchronize()); E.seq = __atomic_load_n(E.told, __ATOMIC_ACQUIRE);
    forget_ahead();                                          // what a prompt had asked for the next layer is not the next one's any more
    for (auto &x : E.x) {                                    // brought in, then neither kept nor sent away
        if (x.stage < 0 || std::any_of(E.swaps.begin(), E.swaps.end(), [&](const swap_t &w) { return &E.x[w.in] == &x; })) continue;
        E.stage_free.push_back(x.stage); x.stage = -1;
    }
    return 1;
}
int qx_after_prompt(void) {
    if (E.lost) return 0;
    if (!E.on || E.full) return 1;
    WAIT(cudaStreamSynchronize(E.st));
    if (!settle_ready(true)) return 0;
    while (!E.waiting.empty()) collect(true);
    if (E.lost) return 0;
    const double t = now(); size_t moved = 0; const size_t limit = (size_t)3 << 30; const int s = E.stage_free.back();
    char *const stage = E.stage + (size_t)s*E.stage_one;
    struct move { int in, out, v; }; std::vector<move> moves;   // the owners change when all the copies are over; an expert is in one move at most
    const auto copy = [&](void *to, const void *from, size_t n, cudaMemcpyKind way) { return copied(cudaMemcpyAsync(to, from, n, way, E.st), "experts after a prompt"); };
    for (size_t k = 0; k < E.shapes.size(); ++k) {
        shape &z = E.shapes[k]; std::vector<int> away, here(z.nv);
        for (size_t i = 0; i < E.x.size(); ++i) if (E.x[i].shape == (int)k && E.x[i].v < 0 && E.x[i].h >= 0) away.push_back((int)i);
        for (int i = 0; i < z.nv; ++i) here[i] = i;
        std::sort(away.begin(), away.end(), [](int a, int b) { return E.x[a].score > E.x[b].score; });
        std::sort(here.begin(), here.end(), [&](int a, int b) { return z.score[a] < z.score[b]; });
        for (size_t i = 0; i < away.size() && i < here.size() && moved < limit; ++i) {
            const int v = here[i], id = away[i], out = z.owner[v]; const expert &x = E.x[id], &y = E.x[out]; char *const to = place(z, v);
            if (x.score <= 1.1f*z.score[v]) break;
            if (y.h >= 0) { if (!copy(to, home(x), z.bytes, cudaMemcpyHostToDevice)) return 0; }
            else if (!copy(stage, home(x), z.bytes, cudaMemcpyHostToDevice) || !copy(home(x), to, z.bytes, cudaMemcpyDeviceToHost) || !copy(to, stage, z.bytes, cudaMemcpyDeviceToDevice)) return 0;
            moves.push_back({id, out, v}); moved += z.bytes; E.stats.bytes_in += z.bytes;
        }
    }
    if (!copied(cudaStreamSynchronize(E.st), "experts after a prompt")) return 0;
    for (const move &m : moves) {
        expert &x = E.x[m.in], &y = E.x[m.out]; shape &z = E.shapes[x.shape];
        if (y.h < 0) { y.h = x.h; x.h = -1; E.stats.bytes_out += z.bytes; }
        y.v = -1; x.v = m.v; z.owner[m.v] = m.in; z.score[m.v] = x.score; --E.held[m.out/QX_EXPERTS]; ++E.held[m.in/QX_EXPERTS];
    }
    E.stats.swaps += moves.size(); forget_lowest();
    if (getenv("DS4_QWEN4_TIMING")) fprintf(stderr, "ds4: Qwen4 packed: %zu experts moved after the prompt, %.2f GiB, %.0f ms\n", moves.size(), moved/1073741824.0, 1e3*(now() - t));
    return 1;
}
uint64_t qx_holds(const qx_layer *layer, int n_layers, uint64_t total, uint64_t budget, uint64_t lend, uint64_t kept, uint64_t host_limit, uint64_t *places) {
    size_t most = 0; int how = 0;
    for (int l = 0; l < n_layers; ++l) if (layer[l].used) most = std::max(most, 2*glu_size(layer[l].gate.type) + down_size(layer[l].down.type));
    const uint64_t stage = STAGE*((most + 4095)/4096*4096), held = qx_card_holds(total, budget, lend, kept, stage, WIDE_STAGE, host_limit, expert_cap(), &how);
    if (places) *places = how ? lend + (how == 2 ? stage : 0) : 0;
    return held;
}
void *qx_lent(uint64_t *bytes) { if (bytes) *bytes = E.lent ? E.lent_bytes : M.lend; return E.lent ? E.lent : M.lend ? M.experts : nullptr; }
int qx_lend(void) {
    if (E.lost) return 0;
    if (!E.lent) {
        if (M.lend && !M.away) { WAIT(cudaDeviceSynchronize()); M.away = true; }
        return 1;
    }
    if (E.away && std::all_of(E.shapes.begin(), E.shapes.end(), [](const shape &z) { return std::all_of(z.owner.begin() + z.own, z.owner.end(), [](int o) { return o < 0; }); })) return 1;
    WAIT(cudaDeviceSynchronize());
    if (!settle_ready(true)) return 0;
    while (!E.waiting.empty()) collect(true);
    if (E.lost) return 0;
    // First the only copies of experts that must leave, each over the second copy of the most used expert that stays and has one.  The
    // owners change when all of them are home.
    struct move { int id, gives; }; std::vector<move> moves;
    for (auto &z : E.shapes) { std::vector<int> two; bool known = false; for (int v = z.own; v < z.nv; ++v) {
        if (z.owner[v] < 0 || E.x[z.owner[v]].h >= 0) continue;
        if (!known) {
            for (int i = 0; i < z.own; ++i) if (z.owner[i] >= 0 && E.x[z.owner[i]].h >= 0) two.push_back(z.owner[i]);
            std::sort(two.begin(), two.end(), [](int a, int b) { return E.x[a].score != E.x[b].score ? E.x[a].score < E.x[b].score : a > b; }); known = true;
        }
        if (two.empty()) return moves.empty() ? 0 : lose("lent places");      // never: memory has a place for each expert that is not in `own`
        moves.push_back({z.owner[v], two.back()}); two.pop_back();
        if (!copied(cudaMemcpyAsync(home(E.x[moves.back().gives]), place(z, v), z.bytes, cudaMemcpyDeviceToHost, E.st), "lent places")) return 0;
    } }
    if (!moves.empty() && !copied(cudaStreamSynchronize(E.st), "lent places")) return 0;
    for (const move &m : moves) { expert &x = E.x[m.id], &gives = E.x[m.gives]; x.h = gives.h; gives.h = -1; E.stats.bytes_out += E.shapes[x.shape].bytes; }
    for (auto &z : E.shapes) for (int v = z.own; v < z.nv; ++v) {
        if (z.owner[v] >= 0) { E.x[z.owner[v]].v = -1; --E.held[z.owner[v]/QX_EXPERTS]; }
        z.owner[v] = -1; z.score[v] = 2e30f;                 // nobody takes it
    }
    E.away = true; forget_lowest();
    return 1;
}
// A copy that fails here leaves all as it was, the places lent and every expert in memory: the next pass asks again.
int qx_lend_back(void) {
    if (E.lost) return 0;
    if (M.away) {                                         // its experts, after the prompt
        WAIT(cudaDeviceSynchronize());
        TRY(cudaMemcpyAsync(M.experts, M.copy, M.held, cudaMemcpyHostToDevice, E.st)); TRY(cudaStreamSynchronize(E.st));
        M.away = false;
    }
    if (!E.lent || !E.away) return 1;
    WAIT(cudaDeviceSynchronize());                        // the prompt is done with it
    forget_ahead();                                      // half of what waits may be in the places that go back
    while (!E.waiting.empty()) collect(true);
    if (E.lost) return 0;
    const double t = now(); size_t moved = 0; std::vector<std::vector<int>> back(E.shapes.size());      // who comes in the places of each size, once all are there
    for (size_t k = 0; k < E.shapes.size(); ++k) {
        shape &z = E.shapes[k]; std::vector<int> &away = back[k]; const int n = z.nv - z.own;
        for (size_t i = 0; i < E.x.size(); ++i) if (E.x[i].shape == (int)k && E.x[i].v < 0 && E.x[i].h >= 0) away.push_back((int)i);
        if ((int)away.size() < n) return 0;                  // as many left as there are places
        std::partial_sort(away.begin(), away.begin() + n, away.end(), [](int a, int b) { return E.x[a].score != E.x[b].score ? E.x[a].score > E.x[b].score : a < b; });
        for (int i = 0; i < n; ++i, moved += z.bytes) TRY(cudaMemcpyAsync(place(z, z.own + i), home(E.x[away[i]]), z.bytes, cudaMemcpyHostToDevice, E.st));
    }
    TRY(cudaStreamSynchronize(E.st));
    for (size_t k = 0; k < E.shapes.size(); ++k) {
        shape &z = E.shapes[k];
        for (int v = z.own; v < z.nv; ++v) { const int id = back[k][v - z.own]; E.x[id].v = v; z.owner[v] = id; z.score[v] = E.x[id].score; ++E.held[id/QX_EXPERTS]; }
    }
    E.away = false; forget_lowest();
    if (getenv("DS4_QWEN4_TIMING")) fprintf(stderr, "ds4: Qwen4 packed: %.2f GiB of places back after the prompt, %.0f ms\n", moved/1073741824.0, 1e3*(now() - t));
    return 1;
}
// How often each expert was used over the whole run, on the scale the scores settle at.
int qx_save_profile(const char *path) {
    FILE *f = fopen(path, "wb"); if (!f) return 0;
    bool good = true; for (const auto &x : E.x) { const float v = (float)(x.seen/std::max(1.0, E.passes)/(1 - KEEP)); good = good && fwrite(&v, 4, 1, f) == 1; }
    return fclose(f) == 0 && good;
}
void qx_get_stats(qx_stats *s, int reset) {
    *s = E.stats; double a = 0, b = 0; for (const auto &z : E.shapes) { a += (double)z.nv*z.bytes; b += (double)z.n*z.bytes; } s->resident = b > 0 ? a/b : 0;
    if (reset) E.stats.uses = E.stats.hits = E.stats.bytes_in = E.stats.bytes_out = E.stats.swaps = E.stats.asked = E.stats.found = 0, E.stats.waited = 0;
}
void qx_close(void) { if (E.host) { cudaHostUnregister(E.host); munmap(E.host, E.host_bytes); E.host = nullptr; } if (E.second) { cudaHostUnregister(E.second); munmap(E.second, E.second_bytes); E.second = nullptr; } if (M.on) more_close(); E.on = false; }
}
