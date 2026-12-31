#ifndef DS4_RAM_WATCH_H
#define DS4_RAM_WATCH_H
/* RAM while a model loads.  A count made once, before, holds for that moment only: a load takes 10 to 45 s, and other programs may take
 * what was free (31/12: 2.5 GiB in 38 s, then the kernel killed the server).  So it is counted again every DS4_RAM_EVERY_MS, against what
 * is still to be taken; when it no longer fits, the engine gives up what it can do without, or stops and says how much is missing.
 * C and C++, no other file than ds4_linux_memory.h. */
#include "ds4_linux_memory.h"
#ifdef __cplusplus
#include <chrono>
#else
#include <time.h>
#endif

/* Never taken when the count is made: from the machine, and from the limit of a control group (MEMCAP, a container).  Linux kills when
 * MemAvailable is about 0, the reserves of the kernel being out of it already.  While loading, only half of it is held: this is what others
 * may take at once between two counts, and what keeps a load whose count was tight from giving up for a few MiB. */
#define DS4_RAM_LEFT       ((uint64_t)512 << 20)
#define DS4_RAM_LEFT_GROUP ((uint64_t)256 << 20)
#define DS4_RAM_EVERY_MS   50        /* a count costs 0.13 ms.  A thread that takes memory as fast as it can takes 100 MiB meanwhile */

static inline uint64_t ds4_ram_less(uint64_t a, uint64_t b) { return a > b ? a - b : 0u; }
/* Bytes that can still be taken: `room` with the whole margin left, `low` with half of it; below 0 when others are in the margin already.
 * known: false where nothing can be read, and then nothing is ever refused.  group: a control group has less than the machine. */
typedef struct { int64_t room, low; bool known, group; } ds4_ram_now;

static inline ds4_ram_now ds4_ram_from(uint64_t machine, uint64_t group) {
    ds4_ram_now n = { INT64_MAX, INT64_MAX, false, false };
    if (machine < (uint64_t)1 << 60) {
        n.known = true;
        n.room = (int64_t)machine - (int64_t)DS4_RAM_LEFT; n.low = (int64_t)machine - (int64_t)DS4_RAM_LEFT / 2;
    }
    if (group < (uint64_t)1 << 60) {
        const int64_t room = (int64_t)group - (int64_t)DS4_RAM_LEFT_GROUP, low = (int64_t)group - (int64_t)DS4_RAM_LEFT_GROUP / 2;
        n.known = true;
        if (room < n.room) { n.room = room; n.group = true; }
        if (low < n.low) n.low = low;
    }
    return n;
}
static inline ds4_ram_now ds4_ram_look(void) {
    uint64_t machine = UINT64_MAX, group = UINT64_MAX;
#if defined(__linux__) || defined(_WIN32)
    if (!ds4_linux_nonmovable_memory(&machine)) machine = UINT64_MAX;
    group = ds4_linux_cgroup_room();
#endif
    return ds4_ram_from(machine, group);
}
/* `left` bytes fit, and something stays free even when nothing is left to take: at 0 the kernel kills. */
static inline bool ds4_ram_fits(const ds4_ram_now *n, uint64_t left) { return !n->known || (n->low > 0 && left <= (uint64_t)n->low); }
static inline uint64_t ds4_ram_plus(uint64_t taken, int64_t room) { return room >= 0 ? taken + (uint64_t)room : ds4_ram_less(taken, (uint64_t)-room); }
static inline const char *ds4_ram_limit(bool group) { return group ? "limit of the control group: MEMCAP, or that of the container" : "free in the machine"; }
static inline double ds4_ram_ms(void) {
#ifdef __cplusplus
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6;
#endif
}

/* For the application: one line on stderr that starts with "ds4-error: ", then JSON.  It comes before the sentence for people: application 1.0 shows the last
 * line that has "error" or "missing" in it.  The code and the names do not change; needed: all
 * that the engine takes, with nothing optional; available: what it may have of it; missing: what must be freed for it to start.  MiB. */
static inline void ds4_ram_report(const char *code, const char *model, const char *stage, uint64_t needed, uint64_t available, bool group) {
    const unsigned long long need = (unsigned long long)((needed + 1048575u) >> 20), have = (unsigned long long)(available >> 20);
    char line[320];
    snprintf(line, sizeof(line), "ds4-error: {\"code\":\"%s\",\"model\":\"%s\",\"stage\":\"%s\",\"limit\":\"%s\",\"needed_mib\":%llu,\"available_mib\":%llu,\"missing_mib\":%llu}\n",
             code, model, stage, group ? "group" : "machine", need, have, need > have ? need - have : 0ull);
    fputs(line, stderr);
    fflush(stderr);
}
/* The simple case, a model with nothing to give up: `left` bytes are still to be taken, `taken` of its memory are.  False: said, stop. */
static inline bool ds4_ram_holds(const char *model, const char *stage, uint64_t taken, uint64_t left) {
    const ds4_ram_now now = ds4_ram_look();
    if (ds4_ram_fits(&now, left)) return true;
    const uint64_t all = taken + left, have = ds4_ram_plus(taken, now.room);
    ds4_ram_report("ram_short", model, stage, all, have, now.group);
    fprintf(stderr, "ds4: %s stops: not enough RAM while it loads.  Needed: %.0f MiB; %.0f MiB can be taken (%s).  %.0f MiB missing.  %s, then start again.\n", model,
            (double)all / 1048576.0, (double)have / 1048576.0, ds4_ram_limit(now.group), (double)ds4_ram_less(all, have) / 1048576.0, now.group ? "Raise that limit" : "Close other programs");
    return false;
}
#endif
