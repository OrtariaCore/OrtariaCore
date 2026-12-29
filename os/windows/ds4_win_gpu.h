/* What the card asks for on Windows only, included by the .cu files under #ifdef DS4_WIN_CARD, which ds4_win.h defines.  Never seen by a build for
 * Linux, except by the test that gives the few functions of ds4_win.c it calls (make test-qwen4-moves-windows).
 *
 * 1. Memory the card reads by itself (pinned).  Windows refuses it beyond a part of the RAM, about half of it; no figure is promised
 *    anywhere, so ds4_win_pin_limit() is SUPPOSED and DS4_WIN_PIN_MAX_MIB changes it.  Beyond, the experts sit in ordinary memory:
 *    the same bytes at the same places in the order of the streams, only slower, because the driver passes them through a buffer of its own.
 * 2. The driver may keep launches in a queue until somebody waits.  Where the processor watches the memory of a kernel, or a kernel
 *    watches for a copy, nobody would: ds4_win_flush() sends the queue off. */
#ifndef DS4_WIN_GPU_H
#define DS4_WIN_GPU_H
#ifdef DS4_WIN_CARD

static inline void ds4_win_flush(cudaStream_t stream) {
    if (cudaStreamQuery(stream) == cudaErrorNotReady) (void)cudaGetLastError();
}

/* Pins the start of a block: as much as is allowed and as the driver takes.  The number of bytes pinned, 0 to `bytes`. */
static inline size_t ds4_win_pin_start(void *p, size_t bytes, const char *what) {
    size_t n = (size_t)ds4_win_pin_take(bytes);
    if (n < bytes) { ds4_win_pin_give(n % 4096u); n -= n % 4096u; }
    while (n && cudaHostRegister(p, n, cudaHostRegisterDefault) != cudaSuccess) {
        (void)cudaGetLastError();
        const size_t less = n > ((size_t)512 << 20) ? n / 4u * 3u / 4096u * 4096u : 0;
        ds4_win_pin_give(n - less);
        n = less;
    }
    if (n < bytes) fprintf(stderr, "ds4: Windows: %.2f of the %.2f GiB of %s are pinned, the rest is copied more slowly (DS4_WIN_PIN_MAX_MIB changes the limit)\n",
                           (double)n / 1073741824.0, (double)bytes / 1073741824.0, what);
    return n;
}
static inline void ds4_win_unpin_start(void *p, size_t pinned) {
    if (!pinned) return;
    (void)cudaHostUnregister(p);
    ds4_win_pin_give(pinned);
}

/* Blocks of experts: pinned while it is allowed, ordinary memory after.  `reserve` is kept for the small buffers that come later and must be
 * pinned: it is given back at the first refusal of the driver. */
static struct { void *p; uint64_t bytes; bool pinned; } g_win_block[4096];
static uint32_t g_win_blocks;
static void *g_win_reserve;
static bool g_win_pin_full;
static inline void *ds4_win_host_alloc(uint64_t bytes, unsigned flags) {
    void *p = NULL;
    const bool big = bytes >= (16u << 20) && g_win_blocks < sizeof(g_win_block) / sizeof(g_win_block[0]);
    if (!big) {
        if (cudaHostAlloc(&p, (size_t)bytes, flags) == cudaSuccess) return p;
        (void)cudaGetLastError();
        return NULL;
    }
    if (!g_win_reserve && !g_win_pin_full && cudaHostAlloc(&g_win_reserve, (size_t)256 << 20, cudaHostAllocDefault) != cudaSuccess) {
        (void)cudaGetLastError();
        g_win_reserve = NULL;
    }
    bool pinned = false;
    if (!g_win_pin_full) {
        const uint64_t got = ds4_win_pin_take(bytes);
        pinned = got == bytes && cudaHostAlloc(&p, (size_t)bytes, flags) == cudaSuccess;
        if (!pinned) {
            (void)cudaGetLastError();
            ds4_win_pin_give(got);
            g_win_pin_full = true;
            if (g_win_reserve) (void)cudaFreeHost(g_win_reserve);
            g_win_reserve = NULL;
            fprintf(stderr, "ds4: Windows: %.2f GiB pinned, the experts that follow are copied more slowly (DS4_WIN_PIN_MAX_MIB changes the limit)\n",
                    (double)ds4_win_pin_used() / 1073741824.0);
        }
    }
    if (!pinned && !(p = ds4_win_pages(bytes))) return NULL;
    g_win_block[g_win_blocks].p = p;
    g_win_block[g_win_blocks].bytes = bytes;
    g_win_block[g_win_blocks++].pinned = pinned;
    return p;
}
static inline void ds4_win_host_free(void *p) {
    for (uint32_t i = 0; i < g_win_blocks; i++) {
        if (g_win_block[i].p != p) continue;
        if (g_win_block[i].pinned) { (void)cudaFreeHost(p); ds4_win_pin_give(g_win_block[i].bytes); g_win_pin_full = false; }
        else ds4_win_pages_free(p);
        g_win_block[i] = g_win_block[--g_win_blocks];
        return;
    }
    (void)cudaFreeHost(p);
}
/* True when all of these are pinned: a batch of copies takes no ordinary memory for sure. */
static inline bool ds4_win_all_pinned(void *const *p, uint32_t n) {
    for (uint32_t k = 0; k < n; k++)
        for (uint32_t i = 0; i < g_win_blocks; i++)
            if (!g_win_block[i].pinned && (char *)p[k] >= (char *)g_win_block[i].p && (char *)p[k] < (char *)g_win_block[i].p + g_win_block[i].bytes) return false;
    return true;
}
#endif
#endif
