#ifndef DS4_LINUX_MEMORY_H
#define DS4_LINUX_MEMORY_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* CMA pages can back movable allocations, but not ordinary pinned GPU pages. */
static inline bool ds4_linux_nonmovable_memory_parse(FILE *fp, uint64_t *bytes) {
    char line[256];
    uint64_t available = 0, cma = 0;
    bool found = false;
    while (fgets(line, sizeof(line), fp)) {
        unsigned long long kib;
        if (sscanf(line, "MemAvailable: %llu kB", &kib) == 1) {
            if (kib > UINT64_MAX / 1024u) return false;
            available = (uint64_t)kib * 1024u;
            found = true;
        } else if (sscanf(line, "CmaFree: %llu kB", &kib) == 1) {
            if (kib > UINT64_MAX / 1024u) return false;
            cma = (uint64_t)kib * 1024u;
        }
    }
    if (!found || ferror(fp)) return false;
    *bytes = available > cma ? available - cma : 0;
    return true;
}

static inline bool ds4_linux_nonmovable_memory(uint64_t *bytes) {
#ifdef _WIN32
    *bytes = ds4_win_memory_free();
    return true;
#endif
    /* DS4_RAM_TEST_MEMINFO: another file, for the tests: memory that others take while a model loads, without taking any */
    const char *const other = getenv("DS4_RAM_TEST_MEMINFO");
    FILE *fp = fopen(other && *other ? other : "/proc/meminfo", "r");
    if (!fp) return false;
    const bool ok = ds4_linux_nonmovable_memory_parse(fp, bytes);
    fclose(fp);
    return ok;
}

/* Memory a control group still gives: its limit less what it uses, but for the pages of files, which it takes back.
 * `dir` and every folder above it, down to the first `keep` characters; UINT64_MAX: no limit. */
static inline bool ds4_linux_read_number(const char *dir, const char *name, uint64_t *value) {
    char path[4352], text[64];
    if (snprintf(path, sizeof(path), "%s/%s", dir, name) >= (int)sizeof(path)) return false;
    FILE *fp = fopen(path, "r");
    if (!fp) return false;
    char *end = NULL;
    const bool ok = fgets(text, sizeof(text), fp) != NULL;
    fclose(fp);
    if (!ok) return false;
    *value = !strncmp(text, "max", 3) ? UINT64_MAX : strtoull(text, &end, 10);
    return !end || end != text;
}
static inline uint64_t ds4_linux_group_room(const char *dir, size_t keep, bool v2) {
    char at[4096], path[4352], line[256];
    uint64_t room = UINT64_MAX;
    if (strlen(dir) >= sizeof(at)) return room;
    strcpy(at, dir);
    for (;;) {
        uint64_t limit, used;
        if (ds4_linux_read_number(at, v2 ? "memory.max" : "memory.limit_in_bytes", &limit) && limit < (1ull << 60) &&
            ds4_linux_read_number(at, v2 ? "memory.current" : "memory.usage_in_bytes", &used)) {
            uint64_t files = 0;
            snprintf(path, sizeof(path), "%s/memory.stat", at);
            FILE *fp = fopen(path, "r");
            while (fp && fgets(line, sizeof(line), fp)) {
                unsigned long long n;
                const char *const key = v2 ? line : !strncmp(line, "total_", 6) ? line + 6 : "";
                if (sscanf(key, "active_file %llu", &n) == 1 || sscanf(key, "inactive_file %llu", &n) == 1) files += n;
            }
            if (fp) fclose(fp);
            used = used > files ? used - files : 0u;
            const uint64_t left = limit > used ? limit - used : 0u;
            if (left < room) room = left;
        }
        char *slash = strrchr(at, '/');
        if (!slash || (size_t)(slash - at) < keep) return room;
        *slash = 0;
    }
}
/* Of what its group uses, the part of this process: what it wrote, its heap and its tables. */
static inline uint64_t ds4_linux_own_memory_parse(FILE *fp) {
    char line[256];
    uint64_t own = 0;
    while (fgets(line, sizeof(line), fp)) {
        unsigned long long kib;
        if (sscanf(line, "RssAnon: %llu kB", &kib) == 1 || sscanf(line, "RssShmem: %llu kB", &kib) == 1) own += (uint64_t)kib * 1024u;
    }
    return own;
}
static inline uint64_t ds4_linux_own_memory(void) {
#ifdef _WIN32
    return ds4_win_memory_own();
#endif
    FILE *fp = fopen("/proc/self/status", "r");
    if (!fp) return 0;
    const uint64_t own = ds4_linux_own_memory_parse(fp);
    fclose(fp);
    return own;
}
static inline uint64_t ds4_linux_cgroup_room(void) {
#ifdef _WIN32
    return ds4_win_memory_cap_left();      /* MEMCAP: no control group there, the program holds itself to it */
#endif
    char line[4096], dir[4096 + 64];
    uint64_t room = UINT64_MAX;
    if (getenv("DS4_RAM_TEST_NO_GROUP")) return room;      /* the tests: a made-up machine only, not the group they run in */
    FILE *fp = fopen("/proc/self/cgroup", "r");
    while (fp && fgets(line, sizeof(line), fp)) {
        line[strcspn(line, "\n")] = 0;
        char *names = strchr(line, ':'), *path = names ? strchr(names + 1, ':') : NULL;
        if (!path) continue;
        *path++ = 0;
        const bool v2 = !names[1];
        if (!v2 && strcmp(names + 1, "memory")) continue;
        const char *const top = v2 ? "/sys/fs/cgroup" : "/sys/fs/cgroup/memory";
        if (!strcmp(path, "/") || strstr(path, "..")) *path = 0;      /* the group of a container is its root */
        snprintf(dir, sizeof(dir), "%s%s", top, path);
        const uint64_t left = ds4_linux_group_room(dir, strlen(top), v2);
        if (left < room) room = left;
    }
    if (fp) fclose(fp);
    return room;
}
/* All that this process may hold: `mine` of it is no longer in `available`, the free memory of the machine; `group`: what its
 * control groups still give (ds4_linux_cgroup_room), `own` of what they use being its own.  The rest is held by others. */
static inline uint64_t ds4_linux_process_room(uint64_t available, uint64_t mine, uint64_t group, uint64_t own) {
    const uint64_t machine = available > UINT64_MAX - mine ? UINT64_MAX : available + mine;
    const uint64_t limit = group > UINT64_MAX - own ? UINT64_MAX : group + own;
    return limit < machine ? limit : machine;
}

#endif
