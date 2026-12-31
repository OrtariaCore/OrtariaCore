// The rows of the n-gram table (IQ4_NL, 72 bytes for 128 values), 16 for a token: from memory, or from the disk with every
// read of a token in flight at once.  io_uring by its system calls; without it (containers often refuse it), several threads
// that read, DS4_QWEN4_NGRAM_THREADS of them (32; 1: one read after the other), from the same lists in the same order.
// Sending a read takes the kernel about 10 us of the calling thread; a thread of the ring does it instead, awake while the
// answers go on (DS4_QWEN4_NGRAM_POLL=0: the caller sends them).  The rows of a pass go to several threads
// of the kernel at once (DS4_QWEN4_NGRAM_ASYNC=0: one after the other, those already in its cache come back on the spot; a pass
// then waited 0.5 ms instead of 0.4, and answers came out as fast, give or take the noise).  A prompt is
// read in slices of 256 tokens (4096 rows), each row once, by place on the disk, DEPTH reads always on their way.
// DS4_QWEN4_PLE_CACHE_MIB: rows read once stay in that much memory, 76 bytes each, one place for a row; the 4 KiB pages they
// came in then leave the cache of the kernel at once.  A row asked twice in a batch is read once, with or without it.
#include "qx.h"
#include "ngram_row.h"
#include "../../ds4_ram_watch.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <mutex>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
enum { ROW = 72, DEPTH = 256, SLICE = 4096, FRESH = -1, KNOWN = -2, PAGE = 4096 };
struct ring {
    int fd = -1; bool poll = false; void *maps[3] = {}; size_t bytes[3] = {}; unsigned *sq_flags, *sq_head, *sq_tail, *sq_mask, *sq_array, *cq_head, *cq_tail, *cq_mask; io_uring_sqe *sqe; io_uring_cqe *cqe;
    bool open(bool apart) {
        io_uring_params p; memset(&p, 0, sizeof p);
        if (apart) { p.flags = IORING_SETUP_SQPOLL; p.sq_thread_idle = 20; }       // ms: more than a pass
        poll = apart;
        fd = (int)syscall(__NR_io_uring_setup, DEPTH, &p);
        if (fd >= 0 && apart && !(p.features & IORING_FEAT_SQPOLL_NONFIXED)) { ::close(fd); fd = -1; }
        if (fd < 0) return false;
        const size_t sizes[3] = {p.sq_off.array + p.sq_entries*4, p.cq_off.cqes + p.cq_entries*sizeof(io_uring_cqe), p.sq_entries*sizeof(io_uring_sqe)};
        const off_t at[3] = {IORING_OFF_SQ_RING, IORING_OFF_CQ_RING, (off_t)IORING_OFF_SQES};
        for (int i = 0; i < 3; ++i) {
            void *const m = mmap(0, sizes[i], PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, at[i]);
            if (m == MAP_FAILED) { close(); return false; }
            maps[i] = m; bytes[i] = sizes[i];
        }
        char *const s = (char *)maps[0], *const c = (char *)maps[1]; sqe = (io_uring_sqe *)maps[2];
        sq_flags = (unsigned *)(s + p.sq_off.flags); sq_head = (unsigned *)(s + p.sq_off.head); sq_tail = (unsigned *)(s + p.sq_off.tail); sq_mask = (unsigned *)(s + p.sq_off.ring_mask); sq_array = (unsigned *)(s + p.sq_off.array);
        cq_head = (unsigned *)(c + p.cq_off.head); cq_tail = (unsigned *)(c + p.cq_off.tail); cq_mask = (unsigned *)(c + p.cq_off.ring_mask); cqe = (io_uring_cqe *)(c + p.cq_off.cqes);
        return true;
    }
    void close() {                                            // nothing may be on its way
        for (int i = 0; i < 3; ++i) { if (maps[i]) munmap(maps[i], bytes[i]); maps[i] = nullptr; }
        if (fd >= 0) ::close(fd);
        fd = -1;
    }
};
uint8_t *place(size_t rows) { uint8_t *const p = (uint8_t *)malloc(rows*ROW); if (!p) { fprintf(stderr, "ds4: Qwen n-grams: no memory\n"); abort(); } return p; }
// The reads without io_uring: a list that grows while they work, until `wait`, where the caller reads too.
struct wanted { uint32_t row; uint8_t *to; };
bool one(uint32_t row, uint8_t *to);
struct readers {
    std::vector<std::thread> threads; std::mutex m; std::condition_variable go, done;
    const wanted *list = nullptr; size_t posted = 0, taken = 0, ended = 0; int error = 0; bool stop = false;
    ~readers() { close(); }
    void open(size_t n) {
        if (threads.size() + 1 == n) return;
        close();
        try { while (threads.size() + 1 < n) threads.emplace_back([this] { work(); }); }
        catch (const std::system_error &) { }                 // those that are there do it, or the caller alone
    }
    void close() {                                            // the reads under way end first
        { const std::lock_guard<std::mutex> l(m); stop = true; }
        go.notify_all();
        for (auto &t : threads) t.join();
        threads.clear(); stop = false; list = nullptr; posted = taken = ended = 0; error = 0;
    }
    void post(const wanted *l, size_t n) {                    // n more at the end of the list, which does not move until `wait`
        if (!n) return;
        { const std::lock_guard<std::mutex> k(m); list = l; posted += n; }
        for (size_t i = 0; i < n && i < threads.size(); ++i) go.notify_one();
    }
    void some(std::unique_lock<std::mutex> &l) {              // a share of what is left: large ones first, then one by one
        const size_t left = posted - taken, n = std::max<size_t>(1, left/(4*(threads.size() + 1))), from = taken; const bool skip = error != 0; const wanted *const w = list;
        taken += n;
        l.unlock();
        int bad = 0;
        for (size_t i = from; i < from + n && !bad && !skip; ++i) if (!one(w[i].row, w[i].to)) bad = errno ? errno : EIO;
        l.lock();
        if (bad && !error) error = bad;
        if ((ended += n) == posted) done.notify_all();
    }
    void work() {
        std::unique_lock<std::mutex> l(m);
        while (!stop) if (taken < posted) some(l); else go.wait(l);
    }
    bool wait() {
        std::unique_lock<std::mutex> l(m);
        while (taken < posted) some(l);
        done.wait(l, [this] { return ended == posted; });
        const int e = error; posted = taken = ended = 0; error = 0;
        if (e) errno = e;
        return !e;
    }
};
struct table {
    int fd = -1; uint64_t pos = 0, rows = 0; uint8_t *memory = nullptr; ring r; bool uring = false, at_once = true;
    size_t n = 0, left = 0; uint8_t *raw = place(DEPTH), *slice = nullptr; uint32_t row[DEPTH]; int from[DEPTH];      // from: FRESH: read, KNOWN: the cache had it, else the same row before
    uint16_t seen[2*DEPTH];                                                                     // rows of the batch by their value: index + 1
    uint32_t *tag = nullptr; uint8_t *kept = nullptr; uint64_t places = 0;                      // the cache: row + 1 (0: nothing), its bytes
    wanted want[DEPTH]; size_t wants = 0, sent = 0;               // without the ring: what the threads read; `sent`: rows of the batch that went to the ring
    qx_ngram_stats stats = {}; readers threads;
    std::mutex busy; std::atomic<std::thread::id> owner{};
} T;
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

size_t reader_count() {
    const char *const v = getenv("DS4_QWEN4_NGRAM_THREADS"); const long n = v && *v ? strtol(v, nullptr, 10) : 32;
    return (size_t)(n < 1 ? 1 : n > 64 ? 64 : n);
}
bool one(uint32_t row, uint8_t *to) {
    for (size_t done = 0; done < ROW;) {
        const ssize_t k = pread(T.fd, to + done, ROW - done, (off_t)(T.pos + (uint64_t)row*ROW + done));
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) { if (!k) errno = EIO; return false; }
        done += (size_t)k;
    }
    return true;
}
bool enter(unsigned &submit, unsigned wait) {                  // submit: on return, those the kernel did not take
    for (;;) {
        const long k = syscall(__NR_io_uring_enter, T.r.fd, submit, wait, wait ? IORING_ENTER_GETEVENTS : 0, nullptr, 0);
        if (k >= 0) { if ((unsigned)k >= submit) { submit = 0; return true; } submit -= (unsigned)k; continue; }
        if (errno != EINTR && errno != EAGAIN && errno != EBUSY) return false;
    }
}
bool wake() {
    while (syscall(__NR_io_uring_enter, T.r.fd, 0, 0, IORING_ENTER_SQ_WAKEUP, nullptr, 0) < 0) if (errno != EINTR && errno != EAGAIN && errno != EBUSY) return false;
    return true;
}
// The ring no longer answers.  Its last reads still write where they were told: they are waited for, by looking, and if some do
// not come back their places are left to them, with the ring, and others are taken.  From here on, one read after the other.
void lost(size_t away) {
    fprintf(stderr, "ds4: Qwen n-grams: io_uring stopped (%s), %zu threads read instead\n", strerror(errno), reader_count());
    unsigned head = *T.r.cq_head;
    for (const double t = now(); away && now() - t < 2; ) {
        const unsigned tail = __atomic_load_n(T.r.cq_tail, __ATOMIC_ACQUIRE);
        if (head == tail) { usleep(50); continue; }
        for (; head != tail && away; ++head) --away;
        __atomic_store_n(T.r.cq_head, head, __ATOMIC_RELEASE);
    }
    if (away) {
        uint8_t *const was = T.raw; T.raw = place(DEPTH); memcpy(T.raw, was, DEPTH*ROW);      // the rows of the cache are there already, the others are read again
        if (T.slice) T.slice = place(SLICE);                  // `slice` may be at work: it reads all its rows again, into this one
        T.r = ring();                                         // that ring, its mappings and the two places stay as they are: once in the life of a process
    } else T.r.close();
    T.left = 0; T.uring = false;
    T.threads.open(reader_count());
}
// The rows from `at` on that the cache did not have, for the threads
void post(size_t at, size_t end) {
    const size_t was = T.wants;
    for (; at < end; ++at) if (T.from[at] == FRESH) T.want[T.wants++] = {T.row[at], T.raw + at*ROW};
    T.threads.post(T.want, T.wants - was);
}
// Rows for the batch under way, at most DEPTH in all; the caller holds `busy`
bool add(const uint32_t *rows, size_t n) {
    for (size_t i = 0; i < n; ++i) if (rows[i] >= T.rows) { errno = EINVAL; return false; }
    const size_t was = T.n;
    memcpy(T.row + was, rows, n*4); T.n += n; T.stats.asked += n;
    if (T.memory) return true;
    size_t reads = 0;
    for (size_t i = was; i < T.n; ++i) {
        const uint32_t row = T.row[i]; unsigned h = (row*2654435761u) >> 23;
        while (T.seen[h] && T.row[T.seen[h] - 1] != row) h = (h + 1) % (2*DEPTH);
        if (T.seen[h]) { T.from[i] = T.seen[h] - 1; ++T.stats.twice; continue; }
        T.seen[h] = (uint16_t)(i + 1);
        const uint64_t at = T.places ? row % T.places : 0;
        if (T.places && T.tag[at] == row + 1) { memcpy(T.raw + i*ROW, T.kept + at*ROW, ROW); T.from[i] = KNOWN; ++T.stats.hits; }
        else { T.from[i] = FRESH; ++reads; }
    }
    T.stats.reads += reads;
    if (!T.uring) { post(was, T.n); return true; }
    T.sent = T.n;
    if (!reads) return true;
    unsigned tail = *T.r.sq_tail;
    for (size_t i = was; i < T.n; ++i) {
        if (T.from[i] != FRESH) continue;
        const unsigned at = tail++ & *T.r.sq_mask; io_uring_sqe *e = &T.r.sqe[at];
        memset(e, 0, sizeof *e);
        e->opcode = IORING_OP_READ; e->fd = T.fd; e->off = T.pos + (uint64_t)T.row[i]*ROW; e->addr = (uint64_t)(uintptr_t)(T.raw + i*ROW); e->len = ROW; e->user_data = i;
        if (T.r.poll && T.at_once && T.n <= DEPTH/2) e->flags = IOSQE_ASYNC;      // a pass: by several threads at once; a prompt has time
        T.r.sq_array[at] = at;
    }
    if (T.r.poll) {                                           // all are taken; one that cannot be read says it in its answer
        __atomic_store_n(T.r.sq_tail, tail, __ATOMIC_SEQ_CST);
        T.left += reads;
        if (__atomic_load_n(T.r.sq_flags, __ATOMIC_SEQ_CST) & IORING_SQ_NEED_WAKEUP && !wake()) lost(T.left);      // `finish` reads them
        return true;
    }
    __atomic_store_n(T.r.sq_tail, tail, __ATOMIC_RELEASE);
    unsigned out = (unsigned)reads;
    const bool good = enter(out, 0);
    T.left += reads - out;
    if (!good) lost(T.left);                                  // `out` of them never left
    return true;
}
// A slice of a prompt: `busy` is held, nothing is on its way
bool slice(const uint32_t *rows, size_t n, float *out) {
    static uint64_t order[SLICE]; static uint32_t last[SLICE];      // row and place in the slice; the one that reads it
    for (size_t i = 0; i < n; ++i) { if (rows[i] >= T.rows) { errno = EINVAL; return false; } order[i] = (uint64_t)rows[i] << 32 | i; }
    if (!T.slice) T.slice = place(SLICE);
    std::sort(order, order + n);
    size_t reads = 0;
    for (size_t i = 0; i < n; ++i) {
        if (i && order[i] >> 32 == order[i - 1] >> 32) { last[(uint32_t)order[i]] = last[(uint32_t)order[i - 1]]; continue; }
        last[(uint32_t)order[i]] = (uint32_t)reads; order[reads++] = order[i];                    // reads <= i: never over one still to look at, but the one before
    }
    T.stats.asked += n; T.stats.reads += reads; T.stats.twice += n - reads;
    size_t sent = 0, back = 0; bool ok = true;
    const auto plain = [&](size_t i) { ok = one((uint32_t)(order[i] >> 32), T.slice + i*ROW) && ok; };
    while (back < reads && T.uring) {
        unsigned tail = *T.r.sq_tail, more = 0;
        for (; sent < reads && sent - back < DEPTH; ++sent, ++more) {
            const unsigned at = tail++ & *T.r.sq_mask; io_uring_sqe *e = &T.r.sqe[at];
            memset(e, 0, sizeof *e);
            e->opcode = IORING_OP_READ; e->fd = T.fd; e->off = T.pos + (order[sent] >> 32)*ROW; e->addr = (uint64_t)(uintptr_t)(T.slice + sent*ROW); e->len = ROW; e->user_data = sent;
            T.r.sq_array[at] = at;
        }
        if (more) {
            __atomic_store_n(T.r.sq_tail, tail, __ATOMIC_SEQ_CST);
            unsigned left = more;
            const bool good = T.r.poll ? !(__atomic_load_n(T.r.sq_flags, __ATOMIC_SEQ_CST) & IORING_SQ_NEED_WAKEUP) || wake() : enter(left, 0);
            if (!good) { lost(sent - back - (T.r.poll ? 0 : left)); break; }
        }
        unsigned head = *T.r.cq_head; const unsigned end = __atomic_load_n(T.r.cq_tail, __ATOMIC_ACQUIRE);
        if (head == end) { unsigned none = 0; if (!enter(none, 1)) lost(sent - back); continue; }
        for (; head != end; ++head, ++back) { const io_uring_cqe &c = T.r.cqe[head & *T.r.cq_mask]; if (c.res != ROW) plain(c.user_data); }
        __atomic_store_n(T.r.cq_head, head, __ATOMIC_RELEASE);
    }
    if (!T.uring) {                                           // all of them again, whatever came back
        static wanted want[SLICE];
        for (size_t i = 0; i < reads; ++i) want[i] = {(uint32_t)(order[i] >> 32), T.slice + i*ROW};
        T.threads.post(want, reads);
        ok = T.threads.wait();
    }
    if (ok) for (size_t i = 0; i < n; ++i) qwen4_ngram_iq4_nl(T.slice + last[i]*(size_t)ROW, out + i*128, 128);
    return ok;
}
bool start(const uint32_t *rows, size_t n) {
    T.n = T.left = T.wants = T.sent = 0;
    if (!T.memory) memset(T.seen, 0, sizeof T.seen);
    return add(rows, n);
}
// The rows just read take their places, and their pages leave the cache of the kernel.
void keep() {
    for (size_t i = 0; i < T.n; ++i) if (T.from[i] == FRESH) {
        const uint64_t at = T.row[i] % T.places, first = T.pos + (uint64_t)T.row[i]*ROW, page = first/PAGE*PAGE;
        T.tag[at] = T.row[i] + 1; memcpy(T.kept + at*ROW, T.raw + i*ROW, ROW);
        (void)posix_fadvise(T.fd, (off_t)page, (off_t)((first + ROW + PAGE - 1)/PAGE*PAGE - page), POSIX_FADV_DONTNEED);
    }
}
bool finish(float *out) {
    bool ok = true;
    while (T.left) {
        unsigned head = *T.r.cq_head; const unsigned tail = __atomic_load_n(T.r.cq_tail, __ATOMIC_ACQUIRE);
        if (head == tail) { unsigned none = 0; if (!enter(none, 1)) lost(T.left); continue; }
        for (; head != tail; ++head, --T.left) {
            const io_uring_cqe &c = T.r.cqe[head & *T.r.cq_mask];
            if (c.res != ROW) ok = one(T.row[c.user_data], T.raw + c.user_data*ROW) && ok;      // short or refused: the plain way
        }
        __atomic_store_n(T.r.cq_head, head, __ATOMIC_RELEASE);
    }
    if (!T.memory && !T.uring) {
        if (T.sent) { (void)T.threads.wait(); T.wants = 0; post(0, T.n); }      // the ring was lost in this batch: all its rows, whatever came back
        ok = T.threads.wait();
    }
    if (!T.memory && ok) {
        for (size_t i = 0; i < T.n; ++i) if (T.from[i] >= 0) memcpy(T.raw + i*ROW, T.raw + T.from[i]*(size_t)ROW, ROW);
        if (T.places) keep();
    }
    if (ok && out) for (size_t i = 0; i < T.n; ++i) qwen4_ngram_iq4_nl(T.memory ? T.memory + (uint64_t)T.row[i]*ROW : T.raw + i*ROW, out + i*128, 128);
    T.n = 0;
    return ok;
}
}

extern "C" int qx_ngram_open(int fd, uint64_t pos, uint64_t rows, int in_memory) {
    T.fd = fd; T.pos = pos; T.rows = rows;
    (void)posix_fadvise(fd, (off_t)pos, (off_t)(rows*ROW), POSIX_FADV_RANDOM);
    if (in_memory) {
        // The table is a comfort: when the RAM does not hold it, or no longer while it is read, the rows come from the disk
        const size_t n = rows*ROW, part = 64u << 20, some = 8u << 20, beside = 384u << 20; std::atomic<size_t> next{0}, here{0}; std::atomic<bool> ok{true}, room{true}; std::atomic<double> last{0};
        const auto look = [&] {
            double then = last; const double t = ds4_ram_ms();
            if (t - then < DS4_RAM_EVERY_MS || !last.compare_exchange_strong(then, t)) return;
            const ds4_ram_now now = ds4_ram_look();
            if (!ds4_ram_fits(&now, n - here + beside) && room.exchange(false))
                fprintf(stderr, "ds4: RAM is short (%s): %.0f MiB for the Qwen n-grams, %.0f can be; they are read from the disk\n", ds4_ram_limit(now.group), (double)(n + beside)/1048576.0, (double)ds4_ram_plus(here, now.room)/1048576.0);
        };
        look();
        if (room) {
            T.memory = (uint8_t *)mmap(0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (T.memory == MAP_FAILED) { T.memory = nullptr; return 0; }
            std::vector<std::thread> t;
            for (int i = 0; i < 6; ++i) t.emplace_back([&] {
                for (size_t p; ok && room && (p = next.fetch_add(part)) < n;) {
                    const size_t end = p + part < n ? p + part : n;
                    for (size_t a = p; a < end && room;) { const ssize_t k = pread(fd, T.memory + a, end - a < some ? end - a : some, (off_t)(pos + a)); if (k <= 0) { if (k < 0 && errno == EINTR) continue; ok = false; return; } a += (size_t)k; here += (size_t)k; look(); }
                    (void)posix_fadvise(fd, (off_t)(pos + p), (off_t)(end - p), POSIX_FADV_DONTNEED);
                }
            });
            for (auto &x : t) x.join();
            if (!ok || !room) { munmap(T.memory, n); T.memory = nullptr; }
            if (room) return ok;
        }
    }
    const char *mib = getenv("DS4_QWEN4_PLE_CACHE_MIB");
    const uint64_t asked = mib ? strtoull(mib, nullptr, 10) << 20 : 0, places = asked/(ROW + 4) < rows ? asked/(ROW + 4) : rows;
    if (places) {
        // zero pages until a row comes; small ones, so that the memory taken follows the rows
        void *const t = mmap(0, places*4, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0), *const k = mmap(0, places*ROW, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (t == MAP_FAILED || k == MAP_FAILED) {
            if (t != MAP_FAILED) munmap(t, places*4);
            if (k != MAP_FAILED) munmap(k, places*ROW);
            fprintf(stderr, "ds4: Qwen n-grams: no memory for their cache, going on without it\n");
        } else {
            (void)madvise(t, places*4, MADV_NOHUGEPAGE); (void)madvise(k, places*ROW, MADV_NOHUGEPAGE);
            T.tag = (uint32_t *)t; T.kept = (uint8_t *)k; T.places = places;
            fprintf(stderr, "ds4: Qwen n-grams: cache of %.0f MiB, %.1f %% of the rows\n", (double)(places*(ROW + 4))/1048576.0, 100.0*(double)places/(double)rows);
        }
    }
    const char *poll = getenv("DS4_QWEN4_NGRAM_POLL");
    const bool apart = !(poll && !strcmp(poll, "0")) && std::thread::hardware_concurrency() >= 4;
    if (T.r.fd >= 0 && T.r.poll != apart) T.r.close();
    const char *async = getenv("DS4_QWEN4_NGRAM_ASYNC"); T.at_once = !(async && !strcmp(async, "0"));
    T.uring = getenv("DS4_QWEN4_NO_URING") == nullptr && (T.r.fd >= 0 || (apart && T.r.open(true)) || T.r.open(false));
    if (!T.uring) { T.threads.open(reader_count()); fprintf(stderr, "ds4: Qwen n-grams: io_uring is not there, %zu threads read instead\n", reader_count()); }
    return 1;
}
extern "C" int qx_ngram_begin(const uint32_t *rows, size_t n) {
    if (T.fd < 0 || n > DEPTH) { errno = EINVAL; return 0; }
    if (T.owner.load() == std::this_thread::get_id()) (void)qx_ngram_end(nullptr);      // a pass that failed before it used its rows
    T.busy.lock();
    if (start(rows, n)) { T.owner = std::this_thread::get_id(); return 1; }
    (void)finish(nullptr);                                    // those that did leave come back before the place serves again
    T.busy.unlock();
    return 0;
}
extern "C" int qx_ngram_more(const uint32_t *rows, size_t n) {
    if (T.owner.load() != std::this_thread::get_id()) { errno = EINVAL; return 0; }
    if (T.n + n > DEPTH) errno = EINVAL;
    else if (add(rows, n)) return 1;
    (void)qx_ngram_end(nullptr);
    return 0;
}
extern "C" int qx_ngram_end(float *out) { const double t = now(); const bool ok = finish(out); T.stats.waited += now() - t; T.owner = std::thread::id(); T.busy.unlock(); return ok; }
extern "C" int qx_ngram_read(const uint32_t *rows, size_t n, float *out) {
    if (n > DEPTH && T.fd >= 0) {
        if (T.owner.load() == std::this_thread::get_id()) (void)qx_ngram_end(nullptr);
        for (; n && !T.memory && !T.places; ) {
            const size_t k = n < SLICE ? n : SLICE;
            const std::lock_guard<std::mutex> l(T.busy); const double t = now();
            const bool ok = slice(rows, k, out); T.stats.waited += now() - t;
            if (!ok) return 0;
            rows += k; n -= k; out += k*128;
        }
    }
    for (size_t i = 0; i < n; i += DEPTH) {
        const size_t k = n - i < DEPTH ? n - i : DEPTH;
        if (!qx_ngram_begin(rows + i, k) || !qx_ngram_end(out + i*128)) return 0;
    }
    return 1;
}
extern "C" void qx_ngram_get_stats(qx_ngram_stats *s, int reset) {
    if (T.owner.load() == std::this_thread::get_id()) (void)qx_ngram_end(nullptr);
    const std::lock_guard<std::mutex> l(T.busy);
    *s = T.stats; if (reset) T.stats = {};
}
extern "C" void qx_ngram_close(void) {                         // the file stays the caller's, the ring waits for another one
    if (T.owner.load() == std::this_thread::get_id()) (void)qx_ngram_end(nullptr);
    const std::lock_guard<std::mutex> l(T.busy);
    T.threads.close();
    if (T.memory) munmap(T.memory, T.rows*ROW);
    if (T.places) { munmap(T.tag, T.places*4); munmap(T.kept, T.places*ROW); }
    T.memory = nullptr; T.tag = nullptr; T.kept = nullptr; T.places = 0; T.fd = -1; T.n = 0; T.stats = {}; T.uring = false;
}
extern "C" int qx_ngram_in_memory(void) { return T.memory != nullptr; }
