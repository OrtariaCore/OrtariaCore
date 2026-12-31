// The rows of the n-gram table on the CPU: read from a file that is not aligned on its pages, with a cache of every size, with
// io_uring and without, against the plain decoding of the same bytes.  test_qwen4_ngram   (make test-qwen4-ngram)
#include "../cuda/qwen4/ngram_row.h"
#include "../cuda/qwen4/qx.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <set>
#include <thread>
#include <unistd.h>
#include <vector>
enum { ROW = 72, ROWS = 200000, POS = 12345 };
static int failed;
static void verdict(bool good, const char *what) { printf("%-86s %s\n", what, good ? "ok" : "FAILED"); failed += !good; }

// The rings of this process: their mappings, their descriptors (closed if asked: nothing can be asked of the kernel any more)
#ifdef _WIN32
static int rings(bool shut) { return ds4_win_uring_open(shut); }      // os/windows: reads that go out together, asked for in the same way
static int mappings() { return ds4_win_uring_maps(); }
#else
static int rings(bool shut) {
    int n = 0;
    for (int fd = 3; fd < 256; ++fd) {
        char name[64], to[64] = ""; snprintf(name, sizeof name, "/proc/self/fd/%d", fd);
        if (readlink(name, to, sizeof to - 1) > 0 && strstr(to, "io_uring")) { ++n; if (shut) close(fd); }
    }
    return n;
}
static int mappings() {
    int n = 0; char line[512]; FILE *const f = fopen("/proc/self/maps", "r");
    while (f && fgets(line, sizeof line, f)) n += strstr(line, "io_uring") != nullptr;
    if (f) fclose(f);
    return n;
}
#endif

// test_qwen4_ngram [part]: 0, 1, 2: without io_uring, with it, with its own thread; 3: the threads; 4: the ring is lost.
// The parts do not depend on each other and can run at once; without a number, all of them.
int main(int argc, char **argv) {
    const int only = argc > 1 ? atoi(argv[1]) : -1; const auto part = [&](int p) { return only < 0 || only == p; };
    std::mt19937 g(5); std::vector<uint8_t> table((size_t)ROWS*ROW);
    for (auto &b : table) b = (uint8_t)g();
    for (size_t i = 0; i < ROWS; ++i) for (int k = 0; k < 4; ++k) { const uint16_t h = (uint16_t)((9 + g() % 8) << 10 | (g() & 1023)); memcpy(&table[i*ROW + k*18], &h, 2); }      // scales that are numbers
    char path[] = "/tmp/qwen4-ngram-XXXXXX"; const int fd = mkstemp(path);
    if (fd < 0) return 1;
    unlink(path);
    if (pwrite(fd, table.data(), table.size(), POS) != (ssize_t)table.size()) return 1;
    // tokens as a text asks them: 16 rows each, half of them seen before, some twice in the batch
    std::vector<std::vector<uint32_t>> ask;
    for (int i = 0; i < 3000; ++i) {
        std::vector<uint32_t> r((i % 9 == 8 ? 16 : i % 9 + 1)*16);
        for (auto &x : r) x = g() % 2 ? g() % 500*397 % ROWS : g() % ROWS;
        if (i % 3 == 0) r[r.size() - 1] = r[0];
        if (i % 7 == 0) for (size_t k = 1; k < r.size(); k += 2) r[k] = r[k - 1];
        ask.push_back(r);
    }
    ask.push_back({0, ROWS - 1, 0, ROWS - 1}); ask.push_back(std::vector<uint32_t>(256, 77));
    { std::vector<uint32_t> r(1000); for (auto &x : r) x = g() % ROWS; ask.push_back(r); }       // more than a batch
    for (size_t n : {257, 4096, 9000}) { std::vector<uint32_t> r(n); for (auto &x : r) x = g() % 3 ? g() % ROWS : g() % 90; ask.push_back(r); }      // slices, with rows asked many times
    std::vector<std::vector<float>> good;
    for (const auto &r : ask) { std::vector<float> v(r.size()*128); for (size_t i = 0; i < r.size(); ++i) qwen4_ngram_iq4_nl(&table[(size_t)r[i]*ROW], &v[i*128], 128); good.push_back(v); }

    for (int uring = 2; uring >= 0; --uring) if (part(uring)) for (const char *mib : {"", "0", "1", "4", "64", "memory"}) {
        if (uring) unsetenv("DS4_QWEN4_NO_URING"); else setenv("DS4_QWEN4_NO_URING", "1", 1);
        setenv("DS4_QWEN4_NGRAM_POLL", uring == 2 ? "1" : "0", 1);                                 // 2: the reads sent by a thread of the ring
        const bool memory = !strcmp(mib, "memory"); const uint64_t size = strtoull(mib, nullptr, 10), places = std::min<uint64_t>((size << 20)/76, ROWS);
        if (*mib && !memory) setenv("DS4_QWEN4_PLE_CACHE_MIB", mib, 1); else unsetenv("DS4_QWEN4_PLE_CACHE_MIB");
        if (!qx_ngram_open(fd, POS, ROWS, memory)) { verdict(false, "open"); continue; }
        int bad = 0; uint64_t hits = 0, twice = 0, reads = 0, asked = 0; std::vector<uint32_t> tag(places, 0);
        for (size_t a = 0; a < ask.size(); ++a) {
            const auto &r = ask[a]; std::vector<float> v(r.size()*128, -1.0f);
            if (a % 11 == 3 && r.size() <= 256) (void)qx_ngram_begin(r.data(), r.size());       // a pass that never came for its rows; the next one asks again
            const int n = a % 11 == 3 && r.size() <= 256 ? 2 : 1;
            const size_t cut = a % 5 == 1 && r.size() > 16 && r.size() <= 256 ? 16*(1 + a % (r.size()/16)) : r.size();      // the first tokens, then the others, one or all
            const auto parts = [&] {
                if (!qx_ngram_begin(r.data(), std::min(cut, r.size()))) return false;
                for (size_t i = cut; i < r.size(); ) { const size_t k = a % 2 ? 16 : r.size() - i; if (!qx_ngram_more(&r[i], k)) return false; i += k; }
                return qx_ngram_end(v.data()) != 0;
            };
            bad += !(r.size() <= 256 ? parts() : qx_ngram_read(r.data(), r.size(), v.data()));
            bad += memcmp(v.data(), good[a].data(), v.size()*4) != 0;
            const size_t batch = !places && !memory && r.size() > 256 ? 4096 : 256;       // a long prompt: by slices
            for (int k = 0; k < n; ++k) for (size_t b = 0; b < r.size(); b += batch) {              // what the counters must say
                std::set<uint32_t> seen; std::vector<uint32_t> in;
                for (size_t i = b; i < std::min(r.size(), b + batch); ++i) {
                    ++asked; if (memory) continue;
                    if (!seen.insert(r[i]).second) ++twice; else if (places && tag[r[i] % places] == r[i] + 1) ++hits; else { ++reads; in.push_back(r[i]); }
                }
                if (places) for (uint32_t x : in) tag[x % places] = x + 1;
            }
        }
        const uint32_t outside[2] = {3, ROWS}; float two[256]; bad += qx_ngram_begin(outside, 2) != 0 || qx_ngram_read(outside, 2, two) != 0;
        // no batch, too many rows, a row that is not there: refused, and the next batch is right
        std::vector<uint32_t> many(250, 5); float three[3*128], want[3*128]; const uint32_t last[3] = {9, 9, 10};
        bad += qx_ngram_more(last, 3) != 0;
        bad += !qx_ngram_begin(many.data(), 250) || qx_ngram_more(many.data(), 7) != 0 || qx_ngram_more(last, 3) != 0;
        bad += !qx_ngram_begin(last, 1) || qx_ngram_more(outside, 2) != 0;
        bad += !qx_ngram_begin(last, 1) || !qx_ngram_more(last + 1, 2) || !qx_ngram_end(three);
        for (int i = 0; i < 3; ++i) qwen4_ngram_iq4_nl(&table[(size_t)last[i]*ROW], want + i*128, 128);
        bad += memcmp(three, want, sizeof want) != 0;
        asked += 254; if (!memory) { twice += 249 + 1; const uint32_t one[] = {5, 9, 9, 10}; for (uint32_t x : one) { if (places && tag[x % places] == x + 1) ++hits; else { ++reads; if (places) tag[x % places] = x + 1; } } }
        qx_ngram_stats s; qx_ngram_get_stats(&s, 1);
        const bool counted = s.asked == asked && s.hits == hits && s.twice == twice && s.reads == reads;
        char line[160]; snprintf(line, sizeof line, "%s, cache \"%s\": %d different, %llu rows, %llu hits, %llu twice, %llu read%s", uring == 2 ? "io_uring, its own thread" : uring ? "io_uring" : "pread", mib, bad,
                                 (unsigned long long)s.asked, (unsigned long long)s.hits, (unsigned long long)s.twice, (unsigned long long)s.reads, counted ? "" : " (NOT AS COUNTED)");
        verdict(!bad && counted, line);
        qx_ngram_get_stats(&s, 0); verdict(!s.asked && !s.reads, "  counters start again");
        qx_ngram_close();
    }
    if (part(3)) {
    // the threads that read without the ring: any number of them, opened and closed many times, and a disk that fails
    setenv("DS4_QWEN4_NO_URING", "1", 1);
    for (const char *threads : {"1", "2", "7", "64", "0", "1000"}) for (const char *mib : {"0", "4"}) {
        setenv("DS4_QWEN4_NGRAM_THREADS", threads, 1); setenv("DS4_QWEN4_PLE_CACHE_MIB", mib, 1);
        int bad = 0;
        for (int again = 0; again < 5; ++again) {
            if (!qx_ngram_open(fd, POS, ROWS, 0)) { verdict(false, "open"); continue; }
            for (size_t a = again*50; a < (size_t)again*50 + 50; ++a) {
                const auto &r = ask[a]; std::vector<float> v(r.size()*128, -1.0f);
                bad += !qx_ngram_begin(r.data(), 16) || (r.size() > 16 && !qx_ngram_more(&r[16], r.size() - 16)) || !qx_ngram_end(v.data()) || memcmp(v.data(), good[a].data(), v.size()*4);
            }
            const auto &r = ask.back(); std::vector<float> v(r.size()*128, -1.0f);
            bad += !qx_ngram_read(r.data(), r.size(), v.data()) || memcmp(v.data(), good.back().data(), v.size()*4);
            if (again % 2) (void)qx_ngram_begin(ask[8].data(), 128);      // closed with reads on their way
            qx_ngram_close();
        }
        char line[160]; snprintf(line, sizeof line, "%s threads asked, cache %s, 5 openings: %d wrong", threads, mib, bad); verdict(!bad, line);
    }
    unsetenv("DS4_QWEN4_NGRAM_THREADS");
    for (const char *mib : {"0", "4"}) {
        setenv("DS4_QWEN4_PLE_CACHE_MIB", mib, 1);
        char cut_path[] = "/tmp/qwen4-ngram-XXXXXX"; const int cut = mkstemp(cut_path);            // half of the table is not there
        unlink(cut_path);
        bool ok = pwrite(cut, table.data(), table.size()/2, POS) == (ssize_t)(table.size()/2) && qx_ngram_open(cut, POS, ROWS, 0);
        std::vector<uint32_t> low(6000), mixed(6000); for (size_t i = 0; i < low.size(); ++i) { low[i] = (uint32_t)(i*13 % (ROWS/2)); mixed[i] = i % 200 == 199 ? (uint32_t)(ROWS - 1 - i) : low[i]; }
        std::vector<float> v(6000*128), w(6000*128); for (size_t i = 0; i < low.size(); ++i) qwen4_ngram_iq4_nl(&table[(size_t)low[i]*ROW], &w[i*128], 128);
        for (int i = 0; ok && i < 20; ++i) {
            errno = 0; ok = !qx_ngram_read(mixed.data(), mixed.size(), v.data()) && errno == EIO;                                          // said, not hidden
            errno = 0; ok = ok && !qx_ngram_read(mixed.data() + 256*i, 256, v.data()) && errno == EIO;
            ok = ok && qx_ngram_read(low.data(), low.size(), v.data()) && !memcmp(v.data(), w.data(), v.size()*4);                         // and the next ones are right
        }
        qx_ngram_close(); close(cut);
        verdict(ok, "a table cut in its middle: refused with an error, then right again");
    }
    }
    if (part(4)) {
    // the ring is lost, before a batch, in the middle of one, or in a prompt: the rows are right all the same, then and after
    unsetenv("DS4_QWEN4_NO_URING");
    for (const char *poll : {"1", "0"}) for (const char *mib : {"0", "4"}) for (int when = 0; when < 4; ++when) {
        setenv("DS4_QWEN4_NGRAM_POLL", poll, 1); setenv("DS4_QWEN4_PLE_CACHE_MIB", mib, 1);
        if (!qx_ngram_open(fd, POS, ROWS, 0)) { verdict(false, "open"); continue; }
        int bad = 0; const int there = rings(false);
        const auto same = [&](size_t a) {
            const auto &r = ask[a]; std::vector<float> v(r.size()*128, -1.0f);
            return qx_ngram_read(r.data(), r.size(), v.data()) && !memcmp(v.data(), good[a].data(), v.size()*4);
        };
        for (size_t a = 0; a < 40; ++a) bad += !same(a);
        const auto &r = ask[8]; std::vector<float> v(r.size()*128, -1.0f);
        if (when == 1) bad += !qx_ngram_begin(r.data(), 64);
        if (when == 3) usleep(60000);                         // the thread of the ring sleeps: what a prompt sends from here on never leaves and never comes back
        rings(true); if (!when) usleep(60000);                // asleep, it must be woken, which is refused
        if (when == 1) bad += !qx_ngram_more(&r[64], r.size() - 64) || !qx_ngram_end(v.data()) || memcmp(v.data(), good[8].data(), v.size()*4) != 0;
        if (when >= 2) bad += !same(ask.size() - 1);          // 9000 rows
        for (size_t a = 40; a < 80; ++a) bad += !same(a);
        bad += !same(ask.size() - 2);
        qx_ngram_close();
        char line[160]; snprintf(line, sizeof line, "ring lost %s, thread %s, cache %s: %d wrong", when == 0 ? "between two batches" : when == 1 ? "in a batch" : when == 2 ? "before a prompt" : "with reads of a prompt that never come back", poll, mib, bad);
        verdict(there && !bad, line);
    }
    // a ring leaves nothing behind when another kind takes its place
    int before = 0;
    for (int i = 0; i < 12; ++i) {
        setenv("DS4_QWEN4_NGRAM_POLL", i % 2 ? "1" : "0", 1);
        if (!qx_ngram_open(fd, POS, ROWS, 0)) verdict(false, "open");
        qx_ngram_close();
        if (i == 1) before = mappings();
    }
    verdict(before > 0 && mappings() == before && rings(false) == 1, "mappings of the rings after 12 openings");
    }
#ifdef __linux__
    if (part(5)) {
    // the RAM is made up (ds4_ram_watch.h): enough for the table, too little from the start, or taken by others while it is read
    char mem[] = "/tmp/ds4-ram-XXXXXX"; close(mkstemp(mem)); setenv("DS4_RAM_TEST_MEMINFO", mem, 1); setenv("DS4_RAM_TEST_NO_GROUP", "1", 1);
    const auto left = [&](long mib) { char next[64]; snprintf(next, sizeof next, "%s.new", mem); FILE *const f = fopen(next, "w"); fprintf(f, "MemAvailable: %ld kB\n", mib << 10); fclose(f); rename(next, mem); };
    const auto reads = [&](int in, uint64_t rows) {              // the first rows of what is open
        const auto &r = ask[8]; std::vector<float> v(r.size()*128, -1.0f);
        for (uint32_t x : r) if (x >= rows) return false;
        return qx_ngram_read(r.data(), r.size(), v.data()) && (in != fd || !memcmp(v.data(), good[8].data(), v.size()*4));
    };
    left(2000); bool ok = qx_ngram_open(fd, POS, ROWS, 1) && qx_ngram_in_memory() && reads(fd, ROWS); verdict(ok, "enough RAM: the table is in memory"); qx_ngram_close();
    left(600); ok = qx_ngram_open(fd, POS, ROWS, 1) && !qx_ngram_in_memory() && reads(fd, ROWS); verdict(ok, "too little RAM: from the disk, the same rows"); qx_ngram_close();
    char big[] = "/tmp/qwen4-ngram-XXXXXX"; const int wide = mkstemp(big); unlink(big); const uint64_t rows = ((uint64_t)1 << 30)/ROW;      // holes: 1 GiB that costs nothing until it is read
    if (ftruncate(wide, (off_t)(POS + rows*ROW))) return 1;
    left(2000); std::thread others([&] { usleep(20000); left(400); });
    ok = qx_ngram_open(wide, POS, rows, 1) && !qx_ngram_in_memory() && reads(wide, rows); others.join(); verdict(ok, "RAM taken while the table is read: given back, from the disk"); qx_ngram_close();
    close(wide); unlink(mem); unsetenv("DS4_RAM_TEST_MEMINFO");
    }
#endif
    printf(failed ? "%d FAILED\n" : "all good\n", failed);
    return failed != 0;
}
