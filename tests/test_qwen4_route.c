/* The router of a decoded layer, products and choices in one launch, against the plain one (ds4_gpu_qwen4_router_topk_tensor)
 * and a sort on the host: 256 experts, 1 to 8 tokens, equal logits among them.  Random data, no model file. */
#include <stddef.h>
#include "ds4_gpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
enum { E = 2048, NE = 256, K = 8, T = 8 };
static int failed;
static void need(int ok, const char *what) { if (!ok) { fprintf(stderr, "%s failed\n", what); exit(1); } }
static float uniform(void) { static unsigned s = 2463534242u; s ^= s << 13; s ^= s >> 17; s ^= s << 5; return (float)(s >> 8) / 8388608.0f - 1.0f; }
static void verdict(const char *what, int bad) { printf("%-60s %d different %s\n", what, bad, bad ? "FAILED" : "ok"); failed += bad != 0; }
int main(void) {
    const size_t size = (size_t)4 << 20;
    float *map = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0), *gate = map + NE * E;
    if (map == MAP_FAILED) return 1;
    for (int r = 0; r < NE; r++) for (int c = 0; c < E; c++) map[r * E + c] = 0.05f * uniform();
    for (int r = 1; r < NE; r++) if (r % 5 == 0) memcpy(map + r * E, map + (r * 7 % r) * E, E * 4);      /* rows, so logits, that repeat */
    for (int r = 200; r < 230; r++) memcpy(map + r * E, map + 3 * E, E * 4);
    for (int c = 0; c < E; c++) gate[c] = 0.05f * uniform();
    need(ds4_gpu_init(), "GPU"); need(ds4_gpu_set_model_map(map, size), "weights"); need(ds4_gpu_m5_iq_reserve(16, 10240), "buffers");
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(T * E * 4), *logits = ds4_gpu_tensor_alloc(T * NE * 4);
    ds4_gpu_tensor *sel[2], *w[2], *sg[2];
    for (int i = 0; i < 2; i++) { sel[i] = ds4_gpu_tensor_alloc(T * K * 4); w[i] = ds4_gpu_tensor_alloc(T * K * 4); sg[i] = ds4_gpu_tensor_alloc(T * 4); need(sel[i] && w[i] && sg[i], "memory"); }
    need(x && logits, "memory");
    static float v[T * E], l[T * NE], first[T * NE], a[2][T * K], g[2][T]; int s[2][T * K];
    int choices = 0, weights = 0, sorted = 0, alone = 0, shared = 0;
    for (int round = 0; round < 40; round++) {
        /* a wide spread, a narrow one, and rounds where every logit is the same */
        const float by = round % 8 == 7 ? 0.0f : round & 1 ? 4.0f : 0.5f;
        for (int i = 0; i < T * E; i++) v[i] = by * uniform();
        for (int n = 8; n >= 1; n--) {
            need(ds4_gpu_tensor_write(x, 0, v, (uint64_t)n * E * 4), "write");
            need(ds4_gpu_qwen4_route_tensor(sel[0], w[0], sg[0], logits, x, map, size, 0, (uint64_t)NE * E * 4, n), "route");
            need(ds4_gpu_qwen4_router_topk_tensor(sel[1], w[1], logits, x, map, size, (uint64_t)NE * E * 4, 0u, E, sg[1], n, NE, K), "router");
            need(ds4_gpu_synchronize(), "synchronize");
            for (int i = 0; i < 2; i++) need(ds4_gpu_tensor_read(sel[i], 0, s[i], n * K * 4) && ds4_gpu_tensor_read(w[i], 0, a[i], n * K * 4) && ds4_gpu_tensor_read(sg[i], 0, g[i], n * 4), "read");
            need(ds4_gpu_tensor_read(logits, 0, l, (uint64_t)n * NE * 4), "read");
            if (n == 8) memcpy(first, l, sizeof l);
            alone += memcmp(first, l, (size_t)n * NE * 4) != 0;
            choices += memcmp(s[0], s[1], n * K * 4) != 0; weights += memcmp(a[0], a[1], n * K * 4) != 0;
            for (int t = 0; t < n; t++) {
                shared += !(fabsf(g[0][t] - g[1][t]) <= 1e-5f);
                const float *const p = l + t * NE; char used[NE] = {0};
                for (int k = 0; k < K; k++) {        /* logits that differ may give the same share: compare them, not the numbers */
                    int best = -1;
                    for (int e = 0; e < NE; e++) if (!used[e] && (best < 0 || p[e] > p[best])) best = e;
                    used[best] = 1;
                    const int got = s[0][t * K + k];
                    sorted += got < 0 || got >= NE || (got != best && fabsf(p[got] - p[best]) > 1e-5f);
                }
            }
        }
    }
    verdict("experts chosen, against the plain router", choices); verdict("their weights, bit for bit", weights);
    verdict("experts chosen, against a sort", sorted); verdict("logits of 1 to 7 tokens, bits of 8", alone); verdict("gate of the shared expert, to 1e-5", shared);
    for (int n = 1; n <= 8; n *= 2) {
        struct timespec b, e; clock_gettime(CLOCK_MONOTONIC, &b);
        for (int i = 0; i < 2000; i++) need(ds4_gpu_qwen4_route_tensor(sel[0], w[0], sg[0], logits, x, map, size, 0, (uint64_t)NE * E * 4, n), "route");
        need(ds4_gpu_synchronize(), "synchronize"); clock_gettime(CLOCK_MONOTONIC, &e);
        printf("%d tokens: %.2f us\n", n, ((double)(e.tv_sec - b.tv_sec) * 1e9 + (double)(e.tv_nsec - b.tv_nsec)) / 2e6);
    }
    printf(failed ? "%d FAILED\n" : "all good\n", failed);
    return failed != 0;
}
