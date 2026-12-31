// The experts of Qwen4 that change places, when a copy fails: no card (cudart_none.cpp).  Every expert has marks of its own; wherever the
// tables say it is, its marks must be there, or the engine must refuse to compute.
#ifndef QX_SOURCE
#define QX_SOURCE "../cuda/qwen4/qx.cu"
#endif
#include QX_SOURCE
#include <random>
#include <sys/wait.h>
extern size_t stub_card; extern long stub_copies, stub_fail; extern bool stub_late;
namespace {
enum { LAYERS = 3, MARK = 256 };
std::vector<std::vector<char>> marks; std::mt19937 rng(5);
// experts the tables put where their bytes are not, or nowhere
int wrong() {
    int n = 0;
    for (int i = 0; i < LAYERS*QX_EXPERTS; ++i) {
        const expert &x = E.x[i]; const char *const on = where(x);
        if (!on && x.h < 0) { ++n; continue; }
        n += (on && memcmp(on, marks[i].data(), MARK)) || (x.h >= 0 && memcmp(home(x), marks[i].data(), MARK));
    }
    for (auto &z : E.shapes) for (int v = 0; v < z.nv; ++v) n += z.owner[v] >= 0 && E.x[z.owner[v]].v != v;
    return n;
}
void shuffle() { for (auto &x : E.x) { x.score = (float)(rng() % 1000)/10; if (x.v >= 0 && E.shapes[x.shape].score[x.v] < 1e30f) E.shapes[x.shape].score[x.v] = x.score; } forget_lowest(); }
int decode(int layer) {
    float part[1]; static int turn = 0;
    for (int i = 0; i < QX_USED; ++i) E.told[16 + i] = (turn*37 + i*29) % QX_EXPERTS;
    ++turn; __atomic_store_n(E.told, E.seq + 1, __ATOMIC_RELEASE);
    return qx_moe_back(layer, part, 1);
}
int answer() { int good = 1; for (int l = 0; l < LAYERS && good; ++l) good = decode(l); if (!good) (void)qx_resync(); return good; }      // as ds4.c does after a pass
int act(int what) {
    if (what == 0) return qx_lend();
    if (what == 1) return qx_lend_back();
    if (what == 2) return qx_after_prompt();
    for (int k = 0; k < 12; ++k) if (!answer()) return 0;
    return 1;
}
const char *const NAMES[] = {"places lent", "places back", "after a prompt", "decoded passes"};
bool open_all(size_t host_limit = (size_t)460 << 20) {
    const int type = M5R_IQ2_XXS; const size_t a = glu_size(type), b = down_size(type), sa = glu_size(M5R_Q8_0), sb = down_size(M5R_Q8_0);
    char name[] = "/dev/shm/ds4-moves-XXXXXX"; const int fd = mkstemp(name); if (fd < 0) return false;
    unlink(name);
    static qx_layer layer[QX_LAYERS] = {}; uint64_t at = 0; std::vector<char> tile(32*QX_WIDTH/256*m5r_block_bytes(type));
    const auto put = [&](qx_tensor &t, int ty, size_t one, int n, uint32_t cols, uint32_t rows) {
        t = {"blk", at, at, one*n, fd, ty, cols, rows};
        if (n > 1) for (int e = 0; e < n; ++e) { for (auto &c : tile) c = (char)rng(); if (pwrite(fd, tile.data(), tile.size(), at + e*one) < 0) exit(9); }
        at += one*n;
    };
    for (int l = 0; l < LAYERS; ++l) {
        qx_layer &q = layer[l]; q.used = 1;
        put(q.gate, type, a, QX_EXPERTS, QX_WIDTH, QX_FF); put(q.up, type, a, QX_EXPERTS, QX_WIDTH, QX_FF); put(q.down, type, b, QX_EXPERTS, QX_FF, QX_WIDTH);
        put(q.sh_gate, M5R_Q8_0, sa, 1, QX_WIDTH, QX_FF); put(q.sh_up, M5R_Q8_0, sa, 1, QX_WIDTH, QX_FF); put(q.sh_down, M5R_Q8_0, sb, 1, QX_FF, QX_WIDTH);
    }
    if (ftruncate(fd, (off_t)at)) return false;
    const size_t one = 2*a + b, MiB = 1 << 20; stub_card = (size_t)4 << 30;
    if (!qx_reserve(64)) return false;
    qx_open_args o = {}; o.map = layer; o.layer = layer; o.n_layers = LAYERS; o.lend = 40*MiB; o.kept = MiB; o.host_limit = host_limit; o.host_spare = 60*MiB;
    size_t f = 0, all = 0; cudaMemGetInfo(&f, &all); stub_card -= f - (STAGE*((one + 4095)/4096*4096) + 530*one + 64*MiB + LAYERS*(2*sa + sb) + 40*MiB); o.reserve = 30*MiB;
    if (!qx_open(&o) || E.full || (E.copies && host_limit) || !E.lent) return false;
    for (auto &x : E.x) { const char *const p = where(x) ? where(x) : home(x); marks.emplace_back(p, p + MARK); }
    return true;
}
// Others take the RAM while the experts are read (ds4_ram_watch.h): `take` MiB once `at` MiB of them are in memory.  The RAM that is free is made
// up, in a file; a process for each case, for the experts are loaded once.
#ifndef DS4_WIN_CARD
int ram(const char *what, size_t limit, long free_mib, long at, long take, int expected) {      // expected: 0 as before, 1 without the second copies, 2 stops
    fflush(stdout);
    if (!fork()) {
        char name[] = "/tmp/ds4-ram-XXXXXX", next[64], said[] = "/tmp/ds4-said-XXXXXX"; close(mkstemp(name)); snprintf(next, sizeof next, "%s.new", name);
        const int out = mkstemp(said); unlink(said); dup2(out, 2);
        std::atomic<bool> end{false}; bool taken = false;
        const auto now_free = [&] {
            const long used = (E.host_written + E.second_written) >> 20; if (used >= at && at >= 0) taken = true;
            FILE *const f = fopen(next, "w"); fprintf(f, "MemAvailable: %ld kB\n", std::max(0L, free_mib - used - (taken ? take : 0)) << 10); fclose(f); rename(next, name);
        };
        now_free(); setenv("DS4_RAM_TEST_MEMINFO", name, 1); setenv("DS4_RAM_TEST_NO_GROUP", "1", 1);
        std::thread t([&] { while (!end) { now_free(); usleep(500); } });
        const bool good = open_all(limit); end = true; t.join(); unlink(name);
        int twice = 0, lent = 0; for (auto &x : E.x) twice += x.v >= 0 && x.h >= 0; for (auto &z : E.shapes) lent += z.nv - z.own;
        int bad = good && wrong() ? 1 : 0;
        if (good) for (int what : {3, 2, 0, 1, 3, 2, 0, 1}) { shuffle(); if (!act(what) || wrong()) bad = 1; }      // and it works as before with what is left
        char text[8192] = ""; const ssize_t n = pread(out, text, sizeof text - 1, 0); text[n > 0 ? n : 0] = 0;
        const char *const line = strstr(text, "ds4-error: "); long need = 0, have = 0, miss = 0;
        const int read = line ? sscanf(line, "ds4-error: {\"code\":\"ram_short\",\"model\":\"Qwen4\",\"stage\":\"loading\",\"limit\":\"machine\",\"needed_mib\":%ld,\"available_mib\":%ld,\"missing_mib\":%ld}", &need, &have, &miss) : 0;
        const bool right = expected == 2 ? !good && !E.host && !E.second && read == 3 && miss > 0 && miss == need - have : good && !bad && !line && (expected ? twice == lent && !E.second && !E.copies : twice > lent && E.second);
        if (good) printf("%-74s goes on, %3d second copies, %3d of them needed%s\n", what, twice, lent, right ? "" : "  FAILED"); else printf("%-74s stops: %ld MiB missing%s\n", what, miss, right ? "" : "  FAILED");
        if (!right) fputs(text, stdout);
        fflush(stdout); _exit(!right);
    }
    int s = 0; wait(&s); return !WIFEXITED(s) || WEXITSTATUS(s);
}
int all_ram() {
    const size_t some = (size_t)460 << 20;
    int bad = ram("enough RAM", some, 1500, -1, 0, 0);
    bad |= ram("enough RAM, a copy of every expert", 0, 1700, -1, 0, 0);
    bad |= ram("300 MiB taken before the experts", some, 1200, 0, 300, 1);
    bad |= ram("300 MiB taken after 100 MiB of experts", some, 1200, 100, 300, 1);
    bad |= ram("300 MiB taken after 300 MiB of experts", some, 1200, 300, 300, 1);
    bad |= ram("300 MiB taken after 200 MiB, a copy of every expert", 0, 1350, 200, 300, 1);
    bad |= ram("800 MiB taken before the experts", some, 1200, 0, 800, 2);
    bad |= ram("800 MiB taken after 150 MiB of experts", some, 1200, 150, 800, 2);
    return bad;
}
#else
int all_ram() { return 0; }
#endif
}  // namespace
int main(int argc, char **argv) {
    setenv("DS4_QWEN4_KEEP", "0.9", 1);
    if (argc > 1 && !strcmp(argv[1], "ram")) { const int bad = all_ram(); puts(bad ? "FAILED" : "PASS"); return bad; }
    if (!open_all()) { puts("not opened"); return 1; }
    int twice = 0; for (auto &x : E.x) twice += x.v >= 0 && x.h >= 0;
    printf("%d experts, %d on the card, %d of them in memory too, %d places lent to prompts\n", LAYERS*QX_EXPERTS, E.shapes[0].nv, twice, E.shapes[0].nv - E.shapes[0].own);
    int bad = 0;
    for (int round = 0; round < 6 && !bad; ++round) for (int what : {3, 2, 0, 1, 3, 2}) {        // without a failure first
        shuffle(); if (what == 2) stub_copies = 0;
        if (!act(what) || wrong()) { printf("%s: FAILED without any error\n", NAMES[what]); bad = 1; break; }
    }
    for (int what : {0, 1, 2, 3}) for (int late : {0, 1}) {
        long copies = 0; int tried = 0, lies = 0, refused = 0, kept = 0, stuck = 0, here = 0;
        { int p[2]; if (pipe(p)) return 1; if (!fork()) { shuffle(); if (what == 1) act(0); stub_copies = 0; (void)act(what); if (write(p[1], &stub_copies, sizeof(long)) < 0) _exit(1); _exit(0); } if (read(p[0], &copies, sizeof copies) < 0) return 1; wait(0); close(p[0]); close(p[1]); }
        const auto one_ends = [&] { int s = 0; wait(&s); --here; if (!WIFEXITED(s)) ++stuck; else { lies += WEXITSTATUS(s) >= 2; refused += WEXITSTATUS(s) == 0; kept += WEXITSTATUS(s) == 1; } };
        for (long n = 1; n <= copies; n += std::max(1L, copies/40)) {
            fflush(stdout); ++tried; if (++here > 8) one_ends();
            if (!fork()) {
                alarm(10);                                          // a wait that never ends
                if (!freopen("/dev/null", "w", stderr)) _exit(9);
                shuffle(); if (what == 1) act(0);
                stub_late = late; stub_fail = n; (void)act(what); stub_fail = 0; (void)qx_resync();
                int answers = 0; bool lie = false;                  // what the next requests get
                for (int k = 0; k < 4; ++k) for (int w : {0, 1, 3, 2}) { const int good = act(w); answers += good; lie = lie || (good && wrong()); }
                _exit(lie ? 2 : answers ? 1 : 0);
            }
        }
        while (here) one_ends();
        const bool failed = lies || stuck || !tried; bad |= failed;
        printf("%-15s error %s: %3d failures, %3d refused from then on, %3d went on with the right weights, %3d stuck, %3d WRONG%s\n", NAMES[what], late ? "at the wait" : "at the call", tried, refused, kept, stuck, lies, failed ? "  FAILED" : "");
    }
    puts(bad ? "FAILED" : "PASS"); return bad;
}
