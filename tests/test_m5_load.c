/* NemoChonk: other programs take the RAM while the experts are read.  The real loader (m5_ram_tier_init of ds4.c) on a small model made up
 * here; the card is a stand-in, and so is the RAM that is free: nothing is ever short on the computer that runs this.
 * test_m5_load [part]: 0 to 3, all of them without a number; they do not depend on each other   (make test-m5-load)      -DDS4_SOURCE='"old/ds4.c"' -DOLD: the choices of a former version, when nothing is short */
#include <assert.h>
#include <malloc.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdbool.h>
#include "ds4_linux_memory.h"
static bool made_up_memory(uint64_t *bytes);
static uint64_t made_up_group(void);
#define ds4_linux_nonmovable_memory made_up_memory
#define ds4_linux_cgroup_room made_up_group
#define ds4_gpu_host_alloc fake_host_alloc
#define ds4_gpu_host_free fake_host_free
#define ds4_gpu_m5_expert_upload fake_upload
#define ds4_gpu_tensor_alloc fake_tensor_alloc
#define ds4_gpu_tensor_view fake_tensor_view
#define ds4_gpu_tensor_free fake_tensor_free
#define ds4_gpu_tensor_bytes fake_tensor_bytes
#define ds4_gpu_tensor_write fake_tensor_write
#define ds4_gpu_synchronize fake_synchronize
#define ds4_gpu_m5_weights_print fake_weights_print
#ifndef DS4_SOURCE
#define DS4_SOURCE "../ds4.c"
#endif
#include DS4_SOURCE

enum { LAYERS = 6, EXPERTS = 128, BLOCK = 24576, MB = 1 << 20, EMBEDDINGS = 300, REQUESTS = 128, FREE = 1750 };      /* FREE: 64 MiB more than all of it asks for */
static int failed;
#define CHECK(x) do { if (!(x)) { printf("    FAILED, line %d: %s\n", __LINE__, #x); failed++; } } while (0)

/* The RAM: `base`, less what this process took since, less what the others take from a moment on */
enum { NEVER, ALLOCATING, READING, EMBEDDING };
static struct { uint64_t base, group; int when; long rank; uint64_t take, more; bool pin_refused; } plan;      /* more: a second time, 200 ms later */
static atomic_long allocs, uploads, live_blocks, live_tensors;
static atomic_ullong live_bytes, others, lowest;
static double t_taken, t_free;
static uint64_t own_before;
static uint32_t g_slots;                                /* experts of the card */
static double ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6; }
static void happens(int what, long rank) { if (plan.when == what && plan.rank == rank && !others) { others = plan.take; t_taken = ms(); } }
static uint64_t left_now(void) {
    if (plan.more && others == plan.take && t_taken && ms() - t_taken > 200) others = plan.take + plan.more;
    const uint64_t own = ds4_linux_own_memory(), used = (own > own_before ? own - own_before : 0u) + others, left = plan.base > used ? plan.base - used : 0u;
    if (left < lowest) lowest = left;
    return left;
}
static bool made_up_memory(uint64_t *bytes) {
    static long looks;
    looks = uploads && uploads == 2 * (long)g_slots ? looks + 1 : 0;         /* all the experts are read */
    happens(EMBEDDING, looks);
    *bytes = left_now();
    return true;
}
static uint64_t made_up_group(void) { if (!plan.group) return UINT64_MAX; const uint64_t used = plan.base - left_now(); return plan.group > used ? plan.group - used : 0u; }
void *fake_host_alloc(uint64_t bytes) {
    const long k = ++allocs;
    happens(ALLOCATING, k);
    if (plan.pin_refused && k == plan.rank) return NULL;
    uint64_t *const p = malloc(bytes + 64u);
    memset(p, 0x5a, bytes + 64u);
    p[0] = bytes;
    live_bytes += bytes; live_blocks++;
    (void)left_now();
    return p + 8;
}
void fake_host_free(void *p) {
    if (!p) return;
    live_bytes -= ((uint64_t *)p)[-8]; 
    if (!--live_blocks) t_free = ms();
    free((uint64_t *)p - 8);
}
typedef struct { uint8_t *p; uint64_t bytes; bool view; } fake;
ds4_gpu_tensor *fake_tensor_alloc(uint64_t bytes) { fake *const t = malloc(sizeof(*t)); *t = (fake){ calloc(1, bytes + 1u), bytes, false }; live_tensors++; return (ds4_gpu_tensor *)t; }
ds4_gpu_tensor *fake_tensor_view(const ds4_gpu_tensor *of, uint64_t at, uint64_t bytes) { fake *const t = malloc(sizeof(*t)); *t = (fake){ ((const fake *)of)->p + at, bytes, true }; live_tensors++; return (ds4_gpu_tensor *)t; }
void fake_tensor_free(ds4_gpu_tensor *x) { fake *const t = (fake *)x; if (!t) return; if (!t->view) free(t->p); free(t); live_tensors--; }
uint64_t fake_tensor_bytes(const ds4_gpu_tensor *t) { return ((const fake *)t)->bytes; }
int fake_tensor_write(ds4_gpu_tensor *t, uint64_t at, const void *from, uint64_t bytes) { memcpy(((fake *)t)->p + at, from, bytes); return 1; }
int fake_synchronize(void) { return 1; }
int fake_weights_print(const void *map, uint32_t n, const uint64_t *off, const uint64_t *size, uint64_t out[2]) { (void)map; (void)n; (void)off; (void)size; out[0] += 7; return 1; }
int fake_upload(ds4_gpu_tensor *to, uint64_t at, const void *from, uint64_t bytes) {
    happens(READING, ++uploads);
    memcpy(((fake *)to)->p + at, from, bytes);
    usleep(2000);                                       /* some 300 ms in all */
    return 1;
}

static ds4_model model;
static ds4_weights weights;
static ds4_tensor tensors[2 * (LAYERS + 1) + 2];
static uint64_t experts_bytes;
static void make_model(void) {
    char name[] = "/tmp/ds4-m5-load-XXXXXX";
    const int fd = mkstemp(name);
    assert(fd >= 0);
    unlink(name);
    g_ds4_shape = DS4_SHAPE_MISTRAL5_NANO;
    g_ds4_shape.n_expert = EXPERTS; g_ds4_shape.n_layer = LAYERS + 1; g_ds4_shape.n_nextn_predict = 1;
    memset(&g_ds4_m5, 0, sizeof(g_ds4_m5));
    g_ds4_m5.n_blocks = LAYERS; g_ds4_m5.wide_residual_count = 1;
    for (int i = 0; i < LAYERS; i++) g_ds4_m5.block[i] = (ds4_mistral5_block){ 'M', 'E' };
    g_ds4_m5.gdp_qk_head = g_ds4_m5.gdp_v_head = 16; g_ds4_m5.gdp_qk_head_dim = g_ds4_m5.gdp_v_head_dim = 128;
    uint64_t at = 4096;
    uint32_t r = 7;
    for (int il = 0; il <= LAYERS; il++) for (int down = 0; down < 2; down++) {
        /* three sizes: two of the trunk, that of the draft */
        const uint64_t one = (uint64_t)BLOCK * (il == LAYERS ? 3u : il < 3 ? 5u : 8u) * (down ? 1u : 2u);
        ds4_tensor *const t = &tensors[2 * il + down];
        *t = (ds4_tensor){ .abs_offset = at, .bytes = one * EXPERTS, .type = DS4_TENSOR_PACKED + (il == LAYERS ? 16u : il < 3 ? 17u : 18u) };
        uint32_t *const b = malloc(one);
        for (int e = 0; e < EXPERTS; e++) {
            for (uint64_t i = 0; i < one / 4u; i++) b[i] = r = r * 1664525u + 1013904223u;
            assert(pwrite(fd, b, one, (off_t)(at + (uint64_t)e * one)) == (ssize_t)one);
        }
        free(b);
        at += t->bytes; experts_bytes += t->bytes;
        if (il < LAYERS) *(down ? &weights.layer[il].ffn_down_exps : &weights.layer[il].ffn_up_exps) = t;
        else *(down ? &weights.m5_mtp_down_exps : &weights.m5_mtp_up_exps) = t;
    }
    ds4_tensor *const embd = &tensors[2 * (LAYERS + 1)];
    *embd = (ds4_tensor){ .abs_offset = at, .bytes = (uint64_t)EMBEDDINGS * MB, .type = DS4_TENSOR_Q8_0 };
    ds4_tensor *const output = embd + 1;                /* for the print of the weights of the card */
    *output = (ds4_tensor){ .abs_offset = at + embd->bytes, .bytes = 65536, .type = DS4_TENSOR_Q8_0 };
    weights.output = output;
    assert(!ftruncate(fd, (off_t)(at + embd->bytes + output->bytes)));
    assert(pwrite(fd, "a word", 6, (off_t)(at + embd->bytes - 6u)) == 6);
    weights.token_embd = embd;
    model.fd = fd; model.size = at + embd->bytes + output->bytes;
    model.map = mmap(NULL, model.size, PROT_READ, MAP_SHARED, fd, 0);
    assert(model.map != MAP_FAILED);
}

static ds4_m5_gpu_graph g;
static char said[65536];
static double seconds;
/* As m5_graph_alloc does it, for the RAM. */
static bool load(uint64_t card_mib, bool lend) {
    const uint32_t T = 8, NE = EXPERTS;
    memset(&g, 0, sizeof(g));
    allocs = uploads = 0; others = 0; lowest = UINT64_MAX; t_taken = t_free = 0;
    malloc_trim(0);
    own_before = ds4_linux_own_memory();
    ds4_request_memory_set((size_t)REQUESTS * MB);
    fflush(stderr);
    FILE *const f = tmpfile();
    const int err = dup(2);
    dup2(fileno(f), 2);
    g.ctx_cap = 4096;
    bool ok = m5_packed_plan(&g, &weights, card_mib * MB, true) && m5_pool_alloc(&g);
    assert(ok);
    g_slots = g.ssd_cache_slots;
    own_before = ds4_linux_own_memory();                /* the stand-in of the card is not RAM: from here on */
    if (lend) {
        g.lend_first = g.cls[1].first; g.lend_n = 12;
        g.lend_kind = xcalloc(g.lend_n, 1); g.lend_row = xcalloc(g.lend_n, sizeof(uint32_t));
        for (uint32_t i = 0; i < g.lend_n; i++) g.lend_kind[i] = i % 4u ? M5_LEND_PREFILL : 0u;
    }
    g.ssd_slot_key = xmalloc(g.ssd_n_slots * sizeof(int32_t)); g.ssd_slot_lru = xcalloc(g.ssd_n_slots, sizeof(uint64_t));
    g.ssd_lru_prev = xmalloc(g.ssd_n_slots * sizeof(int32_t)); g.ssd_lru_next = xmalloc(g.ssd_n_slots * sizeof(int32_t));
    for (uint32_t i = 0; i < g.ssd_n_slots; i++) g.ssd_slot_key[i] = g.ssd_lru_prev[i] = g.ssd_lru_next[i] = -1;
    g.ssd_layer_slot = xmalloc((size_t)(LAYERS + 1) * NE * sizeof(int32_t));
    for (size_t i = 0; i < (size_t)(LAYERS + 1) * NE; i++) g.ssd_layer_slot[i] = -1;
    g.ram_tier = true;
    const double t = ms();
    ok = m5_ram_tier_init(&g, &model, &weights, T);
    seconds = (ms() - t) / 1e3;
    g.ram_tier = true;
    fflush(stderr);
    rewind(f);
    said[fread(said, 1, sizeof(said) - 1u, f)] = 0;
    dup2(err, 2); close(err); fclose(f);
    return ok;
}
/* Every expert is where the tables say, byte for byte, and none is nowhere. */
static int wrong(void) {
    int n = 0;
    uint32_t here = 0;
    for (uint32_t il = 0; il <= LAYERS; il++) for (uint32_t e = 0; e < EXPERTS; e++) {
        const size_t k = (size_t)il * EXPERTS + e;
        const m5_slot_class *const c = &g.cls[g.layer_cls[il]];
        const uint8_t *const up = model.map + tensors[2 * il].abs_offset + e * c->up_bytes, *const dn = model.map + tensors[2 * il + 1].abs_offset + e * c->dn_bytes;
        const int32_t v = g.ssd_layer_slot[k], r = g.ram_layer_slot[k];
        if (v < 0 && r < 0) n++;
        if (v >= 0) n += memcmp(((fake *)c->up)->p + ((uint32_t)v - c->first) * c->up_bytes, up, c->up_bytes) || memcmp(((fake *)c->dn)->p + ((uint32_t)v - c->first) * c->dn_bytes, dn, c->dn_bytes);
        if (r >= (int32_t)g.ram_n_slots) { n++; continue; }
        if (r >= 0) { here++; n += memcmp(g.ram_up_ptr[r], up, c->up_bytes) || memcmp(g.ram_dn_ptr[r], dn, c->dn_bytes); }
    }
    n += here != g.ram_n_slots;
    for (uint32_t i = 0; i < g.lend_n; i++) {           /* a lent place has its copy */
        const int32_t key = g.ssd_slot_key[g.lend_first + i];
        if (g.lend_kind[i] && key >= 0 && g.ram_layer_slot[(size_t)((uint32_t)key >> 16) * EXPERTS + ((uint32_t)key & 0xffffu)] < 0) n++;
    }
    if (g.host_embd) n += memcmp(g.host_embd, model.map + weights.token_embd->abs_offset, weights.token_embd->bytes) != 0;
    else n++;
    return n;
}
static void clear(void) {
    m5_graph_free(&g);
    CHECK(!live_blocks && !live_bytes && !live_tensors);
}
typedef struct { uint32_t slots, shadow, marks; bool file; size_t requests; uint64_t print[2]; } choices;
static choices chosen(void) { return (choices){ g.ram_n_slots, g.ram_shadow_n, g.ram_choice.n_marks, g.host_embd_file, ds4_request_memory(), { g.weights_print[0], g.weights_print[1] } }; }
static void show(const char *what, bool ok) {
    const choices c = chosen();
    if (ok) printf("%-66s goes on: %4u experts in RAM, %3u second copies, %u milestones, embeddings %s, requests %3zu MiB, %.2f s, least free %llu MiB\n", what, c.slots, c.shadow, c.marks, c.file ? "file" : "RAM ",
                   c.requests / MB, seconds, (unsigned long long)(lowest / MB));
    else printf("%-66s stops, all given back %.0f ms after the RAM went, least free %llu MiB\n", what, t_free - t_taken, (unsigned long long)(lowest / MB));
}

int main(int argc, char **argv) {
    const int only = argc > 1 ? atoi(argv[1]) : -1;
    setenv("DS4_M5_SHADOW_GIB", "0.18", 1); setenv("DS4_M5_MILESTONES", "4", 1); setenv("DS4_M5_MTP_SEED", "32", 1); setenv("DS4_M5_LEND", "0", 1);
    unsetenv("DS4_M5_HOTLIST"); unsetenv("DS4_M5_GPU_EMBD");
    make_model();
    const uint64_t card = 230;
    printf("experts %llu MiB, %llu of them on the card, embeddings %d\n", (unsigned long long)(experts_bytes / MB), (unsigned long long)card, EMBEDDINGS);

    /* 1. Nothing is taken by others: the choices of the count, whatever the room */
    choices free_choice = {0};
    for (int lend = 0; lend < 2; lend++) for (int room = 0; room < (only < 1 ? 6 : !lend); room++) {
        static const uint64_t at[] = { 4000, 1900, 1750, 1500, 1300, 1000 };
        plan = (typeof(plan)){ .base = at[room] * MB };
        const bool ok = load(card, lend);
        char what[80];
        snprintf(what, sizeof(what), "enough or not from the start, %llu MiB free%s", (unsigned long long)at[room], lend ? ", places lent" : "");
        if (ok) show(what, true); else printf("%-66s does not start\n", what);
        if (ok) { const choices c = chosen(); printf("CHOICE %d %d: %u %u %u %d %zu %016llx%016llx\n", lend, room, c.slots, c.shadow, c.marks, c.file, c.requests, (unsigned long long)c.print[0], (unsigned long long)c.print[1]); }
        else printf("CHOICE %d %d: none\n", lend, room);
        if (ok) CHECK(!wrong());
        CHECK(ok == (room < 5));
        CHECK(!strstr(said, "while loading") && !strstr(said, "while it loads"));
        if (!room && !lend) free_choice = chosen();
        if (!room) CHECK(ok && g.ram_shadow_n > 100u && !g.host_embd_file && chosen().requests == (size_t)REQUESTS * MB && chosen().marks == 4u);
#ifndef OLD
        CHECK(ok != (strstr(said, "ds4-error: {\"code\":\"ram_short\",\"model\":\"NemoChonk\",\"stage\":\"start\"") != NULL));
#endif
        clear();
    }
#ifndef OLD
    /* 2. Others take some of it meanwhile: the comforts go, the load goes on, the weights are right */
    static const struct { int when; long rank; const char *what; } moment[] = {
        { ALLOCATING, 1, "before the first block" }, { ALLOCATING, 6, "between two blocks" }, { ALLOCATING, 14, "during the second copies" },
        { READING, 1, "at the first expert" }, { READING, 200, "halfway through the experts" }, { READING, 380, "at the end of the experts" },
        { EMBEDDING, 1, "before the embeddings" }, { EMBEDDING, 2, "during the embeddings" } };
    for (int lend = 0; lend < 2; lend++) if (only < 0 || only == 1 + lend) for (size_t i = 0; i < sizeof(moment) / sizeof(*moment); i++) for (int much = 0; much < 3; much++) {
        static const uint64_t take[] = { 100, 420, 950 };
        plan = (typeof(plan)){ .base = FREE * (uint64_t)MB, .when = moment[i].when, .rank = moment[i].rank, .take = take[much] * MB, .group = i % 2u && i < 7u && much == 2 ? (FREE - 300) * (uint64_t)MB : 0u };
        const bool ok = load(card, lend);
        char what[96];
        snprintf(what, sizeof(what), "%llu MiB taken %s%s", (unsigned long long)take[much], moment[i].what, lend ? ", places lent" : "");
        show(what, ok);
        CHECK(others == plan.take && lowest > 0);
        const char *const line = strstr(said, "ds4-error: ");
        if (much < 2) {
            CHECK(ok && !wrong() && !line);
            const choices c = chosen();
            CHECK(!memcmp(c.print, free_choice.print, sizeof(c.print)));
            if (!much) CHECK(c.shadow >= 60u && !c.file);
            else CHECK(c.shadow < 100u && strstr(said, "RAM is short while loading"));
            clear();
            continue;
        }
        char stage[16] = "", limit[16] = "";
        unsigned long long need = 0, have = 0, missing = 0;
        CHECK(!ok && line && !strstr(line + 1, "ds4-error: "));
        CHECK(line && sscanf(line, "ds4-error: {\"code\":\"ram_short\",\"model\":\"NemoChonk\",\"stage\":\"%15[a-z]\",\"limit\":\"%15[a-z]\",\"needed_mib\":%llu,\"available_mib\":%llu,\"missing_mib\":%llu}",
                             stage, limit, &need, &have, &missing) == 5);
        CHECK((!strcmp(stage, "loading") || !strcmp(stage, "embeddings")) && !strcmp(limit, plan.group ? "group" : "machine") && missing == need - have && missing > 200 && missing < 400);
        if (line) printf("    %.170s\n", line);
        CHECK(t_free - t_taken < 400);
        clear();
        /* what the message asks for is enough, and not much more than needed */
        const uint64_t back = plan.take - missing * MB;
        plan = (typeof(plan)){ .base = FREE * (uint64_t)MB - back + 8u * MB };
        CHECK(load(card, lend) && !wrong());
        clear();
    }
    if (only < 0 || only == 3) {
    /* 3. A little, then more: twice given up */
    plan = (typeof(plan)){ .base = FREE * (uint64_t)MB, .when = READING, .rank = 40, .take = 350ull * MB, .more = 500ull * MB };
    bool ok = load(card, true);
    show("350 MiB taken, then 500 more 0.2 s later, places lent", ok);
    const char *const once = strstr(said, "RAM is short while loading");
    CHECK(ok && !wrong() && once && strstr(once + 1, "RAM is short while loading"));
    clear();
    /* 4. The driver refuses to pin more: without the second copies it goes on, without the others it says so */
    plan = (typeof(plan)){ .base = 4000ull * MB, .rank = 14, .pin_refused = true };
    ok = load(card, true);
    show("the driver refuses the 14th block: second copies", ok);
    CHECK(ok && !wrong() && !strstr(said, "ds4-error") && g.ram_shadow_n < free_choice.shadow);
    clear();
    plan.rank = 4;
    ok = load(card, false);
    printf("%-66s %s\n", "the driver refuses the 4th block: needed", ok ? "goes on" : "stops");
    CHECK(!ok && strstr(said, "ds4-error: {\"code\":\"ram_pin_failed\",\"model\":\"NemoChonk\""));
    clear();
    }
#endif
    printf("NemoChonk, RAM taken by others while it loads: %s\n", failed ? "FAILED" : "PASS");
    return failed != 0;
}
