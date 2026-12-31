/* NemoChonk: the count of the RAM and what is given up when it is short, on the figures of the real cards of 28/12.  No card. */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "../ds4_linux_memory.h"
#include "../ds4_m5_memory.h"

#define MIB(x) ((uint64_t)(x) * M5_RAM_MIB)
enum { XXS = 24396, S = 29844, EMBD = 816, BUFFERS = 60 };
/* pool: experts, lent: buffers over them, copies: what the lent places need */
static m5_ram_choice start(const char *name, uint64_t room, uint64_t experts, uint64_t pool, uint64_t lent, uint64_t copies, uint64_t shadow, uint64_t grow, uint32_t marks, uint64_t requests) {
    const m5_ram_need n = { .room = MIB(room), .forced = MIB(experts - pool - lent + copies + BUFFERS), .shadow = MIB(shadow), .mark = MIB(27), .n_marks = marks,
                            .grow = MIB(grow), .embd = MIB(EMBD), .requests = MIB(requests) };
    const m5_ram_choice c = m5_ram_choose(&n);
    printf("%-34s room %6llu: total %6llu missing %5llu, copies %4llu/%llu, marks %u/%u, card +%llu, embeddings %s, requests %llu/%llu\n", name, (unsigned long long)room,
           (unsigned long long)(c.total / M5_RAM_MIB), (unsigned long long)(c.missing / M5_RAM_MIB), (unsigned long long)(c.shadow / M5_RAM_MIB), (unsigned long long)shadow,
           c.n_marks, marks, (unsigned long long)(c.grow / M5_RAM_MIB), c.embd_file ? "file" : "RAM", (unsigned long long)(c.requests / M5_RAM_MIB), (unsigned long long)requests);
    /* the total is the count of what was chosen, and it fits unless something is missing */
    assert(c.total == n.forced + M5_RAM_WORK + c.shadow + c.n_marks * n.mark - c.grow + (c.embd_file ? 0 : n.embd) + c.requests);
    assert(c.missing ? c.total == n.room + c.missing && !c.shadow && !c.n_marks && c.grow == n.grow && c.embd_file && c.requests == M5_RAM_REQUESTS : c.total <= n.room);
    /* in order: nothing further is touched while the step before still has something to give */
    if (c.n_marks < marks) assert(!c.shadow);
    if (c.grow) assert(!c.shadow && !c.n_marks);
    if (c.embd_file) assert(c.grow == n.grow);
    if (c.requests < n.requests) assert(c.embd_file);
    return c;
}
static void put(const char *dir, const char *name, const char *text) {
    char p[512];
    snprintf(p, sizeof(p), "%s/%s", dir, name);
    FILE *f = fopen(p, "w");
    assert(f && fputs(text, f) >= 0 && !fclose(f));
}
int main(void) {
    /* `spent`: what the server holds when it counts, 614 MiB of RSS on the 3070 */
    const uint64_t spent = 614;
    m5_ram_choice c;
    /* 3070: 23668 MiB, no swap: killed on 28/12 */
    c = start("8 GB, 3070", 23668 - spent - 512, XXS, 2500, 1113, 1234, 717, 600, 0, 256);
    assert(!c.missing && c.grow && !c.shadow);
    c = start("8 GB, 3070, 23 GiB of limit", 23552 - spent - 256, XXS, 2500, 1113, 1234, 717, 600, 0, 256);
    assert(!c.missing);
    c = start("8 GB, 20 GiB", 20480 - spent - 256, XXS, 2500, 1113, 1234, 717, 600, 0, 256);
    assert(c.missing);
    c = start("8 GB, 16 GiB", 16384 - spent - 256, XXS, 2500, 1113, 1234, 717, 600, 0, 256);
    assert(c.missing);
    /* the cards that ran: under the 24 GiB of MEMCAP, or with the RAM they had, nearly nothing must go */
    c = start("8 GB, plenty", 40000, XXS, 2500, 1113, 1234, 717, 600, 0, 256);
    assert(c.shadow == MIB(717) && !c.grow && !c.embd_file);
    c = start("12 GB, 5070, 24 GiB", 24576 - spent - 256, XXS, 6600, 1113, 1198, 4301, 541, 0, 256);
    assert(!c.missing && c.shadow > MIB(4000) && !c.grow && !c.embd_file);
    c = start("16 GB, 5070 Ti, IQ2_XXS, 24 GiB", 24576 - spent - 256, XXS, 9300, 0, 0, 6963, 900, 0, 512);
    assert(!c.missing && c.shadow > MIB(5500) && !c.grow && !c.embd_file);
    c = start("16 GB, IQ2_S, 24 GiB", 24576 - spent - 256, S, 9300, 1960, 2170, 1024, 900, 0, 512);
    assert(!c.missing && !c.embd_file);
    c = start("24 GB, 4090, IQ2_S, 24 GiB", 24576 - spent - 256, S, 17850, 0, 0, 8192, 0, 8, 1024);
    assert(!c.missing && c.shadow > MIB(7500) && c.n_marks == 8);
    c = start("32 GB, 5090, IQ2_S, 24 GiB", 24576 - spent - 256, S, 25608, 0, 0, 8192, 0, 8, 1024);
    assert(!c.missing && c.shadow == MIB(8192));
    c = start("32 GB, IQ2_XXS, all on the card", 6000, XXS, XXS, 0, 0, 0, 0, 8, 1024);
    assert(!c.missing && c.n_marks == 8);
    c = start("not known", UINT64_MAX / M5_RAM_MIB, S, 9300, 0, 0, 8192, 0, 8, 1024);
    assert(!c.missing && c.shadow == MIB(8192));
    for (int i = 0; i < 200000; i++) {      /* any figures: the count stays exact, and more room never takes more away */
        const m5_ram_need n = { .room = MIB(rand() % 40000), .forced = MIB(rand() % 30000), .shadow = MIB(rand() % 9000), .mark = MIB(27), .n_marks = (uint32_t)(rand() % 9),
                                .grow = MIB(rand() % 1000), .embd = MIB(EMBD), .requests = MIB(64 + rand() % 1000) };
        m5_ram_need more = n; more.room += MIB(rand() % 500);
        const m5_ram_choice a = m5_ram_choose(&n), b = m5_ram_choose(&more);
        assert(a.total == n.forced + M5_RAM_WORK + a.shadow + a.n_marks * n.mark - a.grow + (a.embd_file ? 0 : n.embd) + a.requests || n.grow > n.forced);
        assert(b.missing <= a.missing && b.shadow >= a.shadow && (a.missing ? a.total - a.missing == n.room : a.total <= n.room));
    }
    /* While it loads (m5_ram_again).  5070 Ti: 22 GiB decided for 24 GiB free, others take `gone` when `taken` is in memory */
    {
        const m5_ram_need was = { .forced = MIB(15216), .shadow = MIB(5800), .mark = MIB(27), .n_marks = 8, .embd = MIB(EMBD), .requests = MIB(512) };
        const uint64_t all = 15216 + 384 + 5800 + 216 + EMBD + 512, least = 15216 + 384 + 64;
        for (uint64_t taken = 0; taken <= 21000; taken += 3000) for (uint64_t gone = 0; gone < 9000; gone += 100) {
            m5_ram_need n = was;
            if (taken + gone >= 24000) continue;                    /* the kernel has killed */
            const uint64_t avail = 24000 - taken - gone;
            const ds4_ram_now now = ds4_ram_from(MIB(avail), UINT64_MAX);
            const bool ok = m5_ram_again(&n, MIB(taken), &now, &c);
            const uint64_t total = (n.forced + M5_RAM_WORK + n.shadow + n.mark * n.n_marks + n.embd + n.requests) / M5_RAM_MIB;
            if (24000 - gone >= all + 256) { assert(ok && !memcmp(&n.shadow, &was.shadow, sizeof(n.shadow)) && n.n_marks == 8 && n.embd == was.embd && n.requests == was.requests); continue; }
            assert(ok == (24000 - gone >= least + 256));
            if (!ok) { assert(c.missing && c.total == MIB(least) && c.missing == MIB(least + 512 - (24000 - gone))); continue; }
            assert(24000 - gone < least + 512 ? total == least : total + 512 <= 24000 - gone);      /* the whole margin again, when it can be */
            assert(n.embd == 0 ? !n.shadow && !n.n_marks : n.requests == was.requests);
            m5_ram_need again = n;                                  /* and nothing more at the next count */
            const ds4_ram_now next = ds4_ram_from(MIB(avail + (taken > total ? taken - total : 0)), UINT64_MAX);
            assert(m5_ram_again(&again, MIB(taken < total ? taken : total), &next, &c) && again.shadow == n.shadow && again.n_marks == n.n_marks && again.requests == n.requests);
        }
        const ds4_ram_now none = ds4_ram_from(UINT64_MAX, UINT64_MAX), group = ds4_ram_from(MIB(9000), MIB(4000)), machine = ds4_ram_from(MIB(4000), MIB(3900));
        assert(!none.known && ds4_ram_fits(&none, UINT64_MAX) && group.group && group.room == (int64_t)MIB(3744) && !machine.group && machine.room == (int64_t)MIB(3488));
    }
    /* control groups: the lowest limit on the way up; the pages of files are taken back */
    char top[] = "/tmp/ds4-group-XXXXXX", mid[256], low[300];
    assert(mkdtemp(top));
    snprintf(mid, sizeof(mid), "%s/mid", top); snprintf(low, sizeof(low), "%s/low", mid);
    assert(!mkdir(mid, 0700) && !mkdir(low, 0700));
    put(low, "memory.max", "max\n"); put(low, "memory.current", "5000\n");
    assert(ds4_linux_group_room(low, strlen(top), true) == UINT64_MAX);
    put(mid, "memory.max", "10000\n"); put(mid, "memory.current", "6000\n"); put(mid, "memory.stat", "anon 1000\nactive_file 1500\ninactive_file 500\nfile 9999\n");
    assert(ds4_linux_group_room(low, strlen(top), true) == 6000);
    put(top, "memory.max", "7000\n"); put(top, "memory.current", "6500\n");
    assert(ds4_linux_group_room(low, strlen(top), true) == 500);
    assert(ds4_linux_group_room(low, strlen(mid), true) == 6000);
    put(top, "memory.current", "7500\n");
    assert(ds4_linux_group_room(low, strlen(top), true) == 0);
    put(low, "memory.limit_in_bytes", "9223372036854771712\n"); put(low, "memory.usage_in_bytes", "10\n");
    assert(ds4_linux_group_room(low, strlen(top), false) == UINT64_MAX);
    put(low, "memory.limit_in_bytes", "900\n"); put(low, "memory.usage_in_bytes", "500\n"); put(low, "memory.stat", "active_file 7\ntotal_active_file 100\ntotal_inactive_file 50\n");
    assert(ds4_linux_group_room(low, strlen(top), false) == 550);
    char cmd[300];
#ifdef _WIN32
    snprintf(cmd, sizeof(cmd), "rmdir /s /q \"%%TEMP%%\\%s\"", top + 5);        /* /tmp is the folder of temporary files there */
#else
    snprintf(cmd, sizeof(cmd), "rm -r %s", top);
#endif
    assert(!system(cmd));
    const uint64_t here = ds4_linux_cgroup_room();
    if (here == UINT64_MAX) puts("this process: no limit"); else printf("this process: %llu MiB left in its control group\n", (unsigned long long)(here / M5_RAM_MIB));
    puts("NemoChonk RAM count: PASS");
    return 0;
}
