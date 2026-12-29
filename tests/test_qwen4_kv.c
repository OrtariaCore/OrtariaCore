/* The compact caches of the packed Qwen4 (K, V or both in 8 bits, raw indexer keys in a ring) against the cache in halves, and
 * the scores of a prompt by the tensor cores against the FP32 kernel.  Random data, no model.  test_qwen4_kv [bench] */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include "ds4.h"
#include "ds4_gpu.h"

enum { H = 16, HKV = 2, D = 256, HI = 4, DI = 128, NROT = 64, RATIO = 4, KB = 512, STRIDE = KB * 4 + 4 };
#define SCALE 0.0625f
static int failed;
static void need(int ok, const char *what) { if (!ok) { printf("%s: call failed\n", what); exit(1); } }
static void verdict(bool good, const char *what, double v) { printf("%-64s %.3g %s\n", what, v, good ? "ok" : "FAILED"); failed += !good; }
static uint64_t seed = 88172645463325252ull;
static float uni(void) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return (float)((seed >> 40) / 16777216.0); }
static float normal(void) { return sqrtf(-2 * logf(uni() + 1e-9f)) * cosf(6.2831853f * uni()); }
static float *rnd(uint64_t n, float s) { float *v = malloc(n * 4); for (uint64_t i = 0; i < n; i++) v[i] = s * normal(); return v; }
static ds4_gpu_tensor *mem(uint64_t bytes) { ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes); need(t != NULL, "memory"); return t; }
static ds4_gpu_tensor *up(const void *v, uint64_t bytes) { ds4_gpu_tensor *t = mem(bytes); need(ds4_gpu_tensor_write(t, 0, v, bytes), "write"); return t; }
static void *down(const ds4_gpu_tensor *t, uint64_t at, uint64_t bytes) { void *v = malloc(bytes); need(ds4_gpu_tensor_read(t, at, v, bytes), "read"); return v; }
static float f16(uint16_t h) {
    const int e = h >> 10 & 31, m = h & 1023; const float s = h >> 15 ? -1.0f : 1.0f;
    return s * (e ? ldexpf((float)(m | 1024), e - 25) : ldexpf((float)m, -24));
}
static double seconds(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

typedef struct { bool k8, v8, ring; ds4_gpu_tensor *k, *v, *ik, *bk; } cache;
static uint8_t *base; static uint64_t size, g_q, g_k, g_iq, g_ik;
static ds4_gpu_tensor *pos3, *q, *gate, *iqn;
static uint32_t cap;

/* Tokens [p, p + T) of the whole text: caches, then the keys of the blocks they complete */
static void feed(cache *c, ds4_gpu_tensor *const in[5], uint32_t p, uint32_t T) {
    const uint64_t row[5] = {H * 2 * D * 4, HKV * D * 4, HKV * D * 4, HI * DI * 4, DI * 4};
    ds4_gpu_tensor *w[5];
    for (int i = 0; i < 5; i++) { w[i] = ds4_gpu_tensor_view(in[i], p * row[i], T * row[i]); need(w[i] != NULL, "view"); }
    ds4_gpu_qwen4_set_kv_forms(c->k8, c->v8, c->ring);
    need(ds4_gpu_qwen4_attn_prep_tensor(q, gate, c->k, c->v, iqn, c->ik, w[0], w[1], w[2], w[3], w[4], pos3, base, size, g_q, g_k, g_iq,
                                        T, H, HKV, D, NROT, HI, DI, p, cap, 1e7f, 1e-6f), "prep");
    const uint32_t b0 = p / RATIO, b1 = (p + T) / RATIO;
    if (b1 > b0) need(ds4_gpu_qwen4_idx_block_key_tensor(c->bk, c->ik, pos3, base, size, g_ik, b0, b1 - b0, RATIO, DI, NROT, 1e7f, 1e-6f), "block keys");
    for (int i = 0; i < 5; i++) ds4_gpu_tensor_free(w[i]);
}
/* Relative distance of two outputs, root mean square */
static double far(const float *a, const float *b, uint64_t n) { double x = 0, y = 0; for (uint64_t i = 0; i < n; i++) { const double d = (double)a[i] - b[i]; x += d * d; y += (double)b[i] * b[i]; } return sqrt(x / (y + 1e-30)); }
static float *attend(const cache *c, uint32_t p, uint32_t T, const ds4_gpu_tensor *sel, const ds4_gpu_tensor *n, bool split) {
    ds4_gpu_tensor *o = mem((uint64_t)T * H * D * 4), *part = split ? mem(ds4_gpu_qwen4_attn_part_floats(T, H, D) * 4) : NULL;
    ds4_gpu_qwen4_set_kv_forms(c->k8, c->v8, c->ring);
    need(ds4_gpu_qwen4_attn_decode_tensor(o, q, gate, c->k, c->v, sel, n, part, T, H, HKV, D, p, sel != NULL, STRIDE, SCALE), "attention");
    float *r = down(o, 0, (uint64_t)T * H * D * 4);
    ds4_gpu_tensor_free(o); ds4_gpu_tensor_free(part);
    return r;
}

/* The same rows by the kernels of the prompts: DS4_QWEN4_ATTN_AHEAD=0 is the reference.  1: its bits.  2, two tokens at a time: its
 * bits when all the keys are read, else other rounds.  3: without the low halves of the queries and of the weights. */
static void prompts(const cache *c, uint32_t at, uint32_t T, const int32_t *sel, const uint32_t *n, int times) {
    ds4_gpu_tensor *gs = sel ? up(sel, (uint64_t)T * STRIDE * 4) : NULL, *gn = sel ? up(n, T * 4) : NULL, *o = mem((uint64_t)T * H * D * 4);
    float *r[4]; double ms[4] = {0}; char what[128];
    const int least = T >= 32 ? 0 : 2;                      /* fewer rows: only the pairs take them, against the kernel of the answers */
    for (int how = 3; how >= 0; how--) {
        const char mode[2] = {(char)('0' + how), 0};
        setenv("DS4_QWEN4_ATTN_AHEAD", mode, 1);
        r[how] = attend(c, at, T, gs, gn, false);
        if (!times) continue;
        need(ds4_gpu_synchronize(), "wait"); const double t0 = seconds();
        for (int i = 0; i < times; i++) need(ds4_gpu_qwen4_attn_decode_tensor(o, q, gate, c->k, c->v, gs, gn, NULL, T, H, HKV, D, at, sel != NULL, STRIDE, SCALE), "attention");
        need(ds4_gpu_synchronize(), "wait"); ms[how] = (seconds() - t0) * 1e3 / times;
    }
    unsetenv("DS4_QWEN4_ATTN_AHEAD");
    const uint64_t outs = (uint64_t)T * H * D;
    for (int how = 1; how < 4; how++) {
        const bool same = !memcmp(r[how], r[0], outs * 4), exact = least == 0 && (how == 1 || (how == 2 && !sel));
        const double e = far(r[how], r[0], outs);
        snprintf(what, sizeof what, "attention, %u tokens at %u, %s, way %d: %s", T, at, sel ? "a choice" : "all keys", how, same ? "same bits" : "distance");
        verdict(exact ? same : e < (least ? 1e-3 : how == 2 ? 2e-6 : 1e-3), what, e);
    }
    if (times) printf("  ms: before %.3f, asked ahead %.3f, by two tokens %.3f, without the low halves %.3f\n", ms[0], ms[1], ms[2], ms[3]);
    for (int i = 0; i < 4; i++) free(r[i]);
    ds4_gpu_tensor_free(gs); ds4_gpu_tensor_free(gn); ds4_gpu_tensor_free(o);
}
/* 256 rows after 1K, 4K and 7K keys: random caches, all the keys or 512 blocks of 4, of which two neighbours share about three quarters */
static void long_prompts(void) {
    enum { MOST = 7424, T = 256 };
    const uint64_t line = D + D / 16, bytes = (uint64_t)MOST * HKV * line;
    uint8_t *x = malloc(bytes); int32_t *sel = malloc((size_t)T * STRIDE * 4); uint32_t *n = malloc(T * 4);
    cache c = {.k8 = true, .v8 = true, .ring = true};
    for (int side = 0; side < 2; side++) {
        for (uint64_t i = 0; i < bytes; i++) x[i] = i % line < D / 16 ? (i & 1 ? 0x1c : (uint8_t)(i / line * 37)) : (uint8_t)(255 * uni());
        ds4_gpu_tensor *t = up(x, bytes); if (side) c.v = t; else c.k = t;
    }
    float *v = rnd((uint64_t)T * H * D, 1); need(ds4_gpu_tensor_write(q, 0, v, (uint64_t)T * H * D * 4), "write"); free(v);
    for (uint32_t at = 1024; at <= 7168; at += 3072) {
        prompts(&c, at, T, NULL, NULL, 10);
        const uint32_t blocks = at / RATIO;
        if (blocks < KB) continue;
        for (uint32_t t = 0; t < T; t++) {
            uint32_t m = 0;
            for (uint32_t b = 0, left = KB; b < blocks && left; b++) {
                const uint32_t every = blocks - b, shared = (b * 2654435761u) >> 16 & 1023, own = ((b * 2654435761u) ^ (t * 40503u)) * 2246822519u >> 22;
                if (left < every && (shared * 3 + own) / 4 * blocks >= 1024 * KB) continue;
                for (uint32_t i = 0; i < RATIO; i++) sel[(uint64_t)t * STRIDE + m++] = (int32_t)(b * RATIO + i);
                left--;
            }
            for (uint32_t p = (at + t + 1) / RATIO * RATIO; p <= at + t; p++) sel[(uint64_t)t * STRIDE + m++] = (int32_t)p;
            n[t] = m;
        }
        uint64_t both = 0, one = 0;
        for (uint32_t t = 0; t + 1 < T; t += 2) {
            const int32_t *a = sel + (uint64_t)t * STRIDE, *b = a + STRIDE; uint32_t i = 0, j = 0;
            while (i < n[t] || j < n[t + 1]) { const int32_t u = i < n[t] ? a[i] : INT32_MAX, w = j < n[t + 1] ? b[j] : INT32_MAX; i += u <= w; j += w <= u; both++; }
            one += n[t];
        }
        printf("  %u keys a token, %.2f times that for two\n", n[0], (double)both / (double)one);
        prompts(&c, at, T, sel, n, 10);
    }
    ds4_gpu_tensor_free(c.k); ds4_gpu_tensor_free(c.v); free(x); free(sel); free(n);
}
/* The norm of the hc mixer of a prompt, its int8 columns, steps, factors and injection: both kernels, the same bits */
static void norms(uint32_t T, uint32_t type) {
    enum { DIM = 8192 };
    float *v = rnd((uint64_t)T * DIM, 1); for (uint32_t i = 0; i < 64; i++) v[i] = 0;                      /* two groups of nothing */
    ds4_gpu_tensor *R = up(v, (uint64_t)T * DIM * 4), *gamma = up(v + 5000, DIM * 4), *w; free(v);
    const uint64_t weights = 4u * DIM / 32 * (type == 0 ? 128 : type == 30 ? 64 : 34);
    uint8_t *b = malloc(weights);
    v = rnd(4u * DIM, 0.02f);
    if (type == 0) memcpy(b, v, weights);
    else if (type == 30) for (uint32_t i = 0; i < 4u * DIM; i++) memcpy(b + i * 2, (uint8_t *)(v + i) + 2, 2);
    else for (uint64_t i = 0; i < weights; i++) b[i] = i % 34 == 0 ? (uint8_t)(i * 7) : i % 34 == 1 ? 0x12 : (uint8_t)(255 * uni());
    w = up(b, weights); free(b); free(v);
    const uint64_t bytes[4] = {(uint64_t)T * DIM, (uint64_t)T * DIM / 4, (uint64_t)T * 16, (uint64_t)T * 512};
    static const char *const part[4] = {"int8", "steps and sums", "factors", "injection"};
    void *kept[2][4]; double ms[2];
    for (int quads = 0; quads < 2; quads++) {
        ds4_gpu_tensor *o[4]; for (int i = 0; i < 4; i++) { o[i] = mem(bytes[i]); need(ds4_gpu_tensor_fill_f32(o[i], 0, bytes[i] / 4), "fill"); }
        need(ds4_gpu_qwen4_hc_norm_prompt_tensor(o[0], o[1], o[2], o[3], R, gamma, w, type, T, 1e-6f, quads), "norm");
        need(ds4_gpu_synchronize(), "wait"); const double t0 = seconds();
        for (int i = 0; i < 50; i++) need(ds4_gpu_qwen4_hc_norm_prompt_tensor(o[0], o[1], o[2], o[3], R, gamma, w, type, T, 1e-6f, quads), "norm");
        need(ds4_gpu_synchronize(), "wait"); ms[quads] = (seconds() - t0) * 1e3 / 50;
        for (int i = 0; i < 4; i++) { kept[quads][i] = down(o[i], 0, bytes[i]); ds4_gpu_tensor_free(o[i]); }
    }
    for (int i = 0; i < 4; i++) {
        uint64_t others = 0; for (uint64_t k = 0; k < bytes[i]; k += 4) others += memcmp((uint8_t *)kept[0][i] + k, (uint8_t *)kept[1][i] + k, 4) != 0;
        char what[128]; snprintf(what, sizeof what, "norm of the streams, %u tokens, type %u, %s: other words", T, type, part[i]); verdict(!others, what, (double)others);
        free(kept[0][i]); free(kept[1][i]);
    }
    printf("  ms: before %.3f, by quads %.3f\n", ms[0], ms[1]);
    ds4_gpu_tensor_free(R); ds4_gpu_tensor_free(gamma); ds4_gpu_tensor_free(w);
}

static void scores(uint32_t T, uint32_t N, bool bench) {
    const uint32_t K = N < KB ? N / 2 : KB, first = N * RATIO + 3 - T;          /* the last tokens do not see all the blocks */
    float *fq = rnd((uint64_t)T * HI * DI, 1), *fk = rnd((uint64_t)N * DI, 1);
    uint16_t *hk = malloc((uint64_t)N * DI * 2);
    for (uint64_t i = 0; i < (uint64_t)N * DI; i++) { union { float f; uint32_t u; } x = {.f = fk[i] }; const int e = (int)(x.u >> 23 & 255) - 112; hk[i] = (uint16_t)(x.u >> 16 & 0x8000u) | (uint16_t)(e <= 0 ? 0 : e << 10 | (x.u >> 13 & 1023)); }
    ds4_gpu_tensor *a = up(fq, (uint64_t)T * HI * DI * 4), *b = up(hk, (uint64_t)N * DI * 2), *s[2], *sel[2]; double t[2];
    for (int mm = 0; mm < 2; mm++) {
        s[mm] = mem((uint64_t)T * N * 4); sel[mm] = mem((uint64_t)T * K * 4);
        if (mm) unsetenv("DS4_QWEN4_NO_IDX_MM"); else setenv("DS4_QWEN4_NO_IDX_MM", "1", 1);
        need(ds4_gpu_synchronize(), "wait"); const double t0 = seconds();
        for (int i = 0; i < (bench ? 5 : 1); i++) need(ds4_gpu_qwen4_idx_score_tensor(s[mm], NULL, a, b, T, N, HI, DI, first, RATIO), "scores");
        need(ds4_gpu_synchronize(), "wait"); t[mm] = (seconds() - t0) / (bench ? 5 : 1);
        need(ds4_gpu_qwen4_idx_select_tensor(sel[mm], s[mm], NULL, N, T, K), "choice");
    }
    char name[128];
    float *x = down(s[0], 0, (uint64_t)T * N * 4), *y = down(s[1], 0, (uint64_t)T * N * 4); double gap = 0;
    for (uint64_t i = 0; i < (uint64_t)T * N; i++) { const double d = fabs((double)x[i] - y[i]) / (x[i] < -1e37f ? 1 : 1 + fabs(x[i])); if (!(d <= gap)) gap = d; }
    snprintf(name, sizeof name, "scores of %u tokens, %u blocks: largest gap", T, N); verdict(gap < 3e-5, name, gap);
    int32_t *u = down(sel[0], 0, (uint64_t)T * K * 4), *v = down(sel[1], 0, (uint64_t)T * K * 4); uint64_t same = 0; uint8_t *in = calloc(N, 1);
    for (uint32_t r = 0; r < T; r++) {
        for (uint32_t i = 0; i < K; i++) in[u[(uint64_t)r * K + i]] = 1;
        for (uint32_t i = 0; i < K; i++) same += in[v[(uint64_t)r * K + i]];
        for (uint32_t i = 0; i < K; i++) in[u[(uint64_t)r * K + i]] = 0;
    }
    const double part = 100.0 * (double)same / ((double)T * K);
    snprintf(name, sizeof name, "  the same blocks chosen, %%"); verdict(part >= 99.9, name, part);
    if (bench) printf("  FP32 %.2f ms, tensor cores %.2f ms\n", 1e3 * t[0], 1e3 * t[1]);
    for (int i = 0; i < 2; i++) { ds4_gpu_tensor_free(s[i]); ds4_gpu_tensor_free(sel[i]); }
    ds4_gpu_tensor_free(a); ds4_gpu_tensor_free(b); free(x); free(y); free(u); free(v); free(in); free(fq); free(fk); free(hk);
}

int main(int argc, char **argv) {
    const bool bench = argc > 1 && !strcmp(argv[1], "bench");
    size = 1u << 20; base = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (base == MAP_FAILED) { perror("mmap"); return 1; }
    float *const w = (float *)base;
    for (uint32_t i = 0; i < size / 4; i++) w[i] = 0.8f + 0.4f * uni();
    g_q = 0; g_k = 4096; g_iq = 8192; g_ik = 12288;
    need(ds4_gpu_init(), "card"); need(ds4_gpu_set_model_map(base, size), "map");

    enum { N = 2600, CHUNK = 512, MOST = CHUNK, RING = CHUNK + 4 };
    cap = N + 16;
    uint32_t *p3 = calloc((size_t)cap * 4, 4); for (uint32_t p = 0; p < cap; p++) p3[p * 4] = p3[p * 4 + 1] = p3[p * 4 + 2] = p;
    pos3 = up(p3, (uint64_t)cap * 16); free(p3);
    const uint64_t row[5] = {H * 2 * D, HKV * D, HKV * D, HI * DI, DI};
    ds4_gpu_tensor *in[5], *other[5];                         /* other: what a refused draft would have written */
    for (int i = 0; i < 5; i++) {
        float *v = rnd(N * row[i], 1.0f); in[i] = up(v, N * row[i] * 4); free(v);
        v = rnd(N * row[i], 3.0f); other[i] = up(v, N * row[i] * 4); free(v);
    }
    q = mem((uint64_t)MOST * H * D * 4); gate = mem((uint64_t)MOST * H * D * 4); iqn = mem((uint64_t)MOST * HI * DI * 4);
    /* halves, compact, then with drafts refused: compact, K in halves, V in halves */
    enum { FORMS = 5 };
    static const char *const form[FORMS] = {"halves", "8 bits", "8 bits, refused drafts", "K in halves, V in 8 bits", "K in 8 bits, V in halves"};
    cache c[FORMS];
    const uint64_t small = D + D / 16, whole = D * 2;       /* a row */
    for (int i = 0; i < FORMS; i++) {
        const bool k8 = i && i != 3, v8 = i && i != 4;
        c[i] = (cache){k8, v8, i > 0, mem((uint64_t)cap * HKV * (k8 ? small : whole)), mem((uint64_t)cap * HKV * (v8 ? small : whole)),
                       mem((uint64_t)(i ? RING : cap) * DI * 4), mem((uint64_t)(cap / RATIO + 1) * DI * 2)};
        need(ds4_gpu_tensor_fill_f32(c[i].bk, 0, (uint64_t)(cap / RATIO + 1) * DI / 2), "fill");
    }
    /* the same text: by chunks that do not end on a block, then token by token or by blocks of 8 of which some stay */
    uint32_t p = 0; const uint32_t prompt[] = {CHUNK, 509, CHUNK, 3, CHUNK, 402, 1};
    for (uint32_t i = 0; i < sizeof prompt / 4; p += prompt[i++]) for (int k = 0; k < FORMS; k++) feed(&c[k], in, p, prompt[i]);
    const uint32_t start = p;
    for (uint32_t at = start; at < N; at++) for (int k = 0; k < 2; k++) feed(&c[k], in, at, 1);
    for (int k = 2; k < FORMS; k++) {
        uint32_t kept = 1;
        for (uint32_t at = start; at < N; at += kept, kept = kept % 8 + 1) {
            if (at + 8 <= N) feed(&c[k], other, at, 8);         /* all of it was wrong, the good tokens come after */
            if (kept > N - at) kept = N - at;
            feed(&c[k], in, at, kept);
        }
    }
    const uint64_t rows = (uint64_t)N * HKV, bn = (uint64_t)(N / RATIO) * DI * 2;
    char what[128];
    uint8_t *b0 = down(c[0].bk, 0, bn);
    for (int k = 1; k < FORMS; k++) {
        uint8_t *b = down(c[k].bk, 0, bn);
        snprintf(what, sizeof what, "block keys of the ring, same bits: %s", form[k]); verdict(!memcmp(b0, b, bn), what, 0);
        free(b);
    }
    free(b0);
    for (int i = 0; i < 2; i++) {
        uint16_t *h = down(i ? c[0].v : c[0].k, 0, rows * whole); uint8_t *x = down(i ? c[1].v : c[1].k, 0, rows * small);
        double worst = 0;
        for (uint64_t r = 0; r < rows; r++) for (int b = 0; b < D / 32; b++) {
            const uint8_t *const at = x + r * small; uint16_t s; memcpy(&s, at + b * 2, 2); const float d = f16(s);
            for (int j = 0; j < 32; j++) { const double e = fabs((double)d * (int8_t)at[D / 16 + b * 32 + j] - f16(h[r * D + b * 32 + j])) / (d + 1e-20); if (!(e <= worst)) worst = e; }
        }
        verdict(worst < 0.6, i ? "values in 8 bits: largest error, in steps" : "keys in 8 bits: largest error, in steps", worst);
        for (int k = 2; k < FORMS; k++) {                   /* each side has the bits of the cache where both have its form */
            const bool q8 = i ? c[k].v8 : c[k].k8; const uint64_t bytes = rows * (q8 ? small : whole);
            uint8_t *y = down(i ? c[k].v : c[k].k, 0, bytes);
            snprintf(what, sizeof what, "  same bits: %s", form[k]); verdict(!memcmp(q8 ? (void *)x : (void *)h, y, bytes), what, 0);
            free(y);
        }
        free(h); free(x);
    }

    /* the keys and the values alone, as the predictor writes them: the same bits */
    for (int i = 0; i < 2; i++) {
        const uint64_t bytes = rows * (i ? small : whole);
        ds4_gpu_tensor *k = mem(bytes), *v = mem(bytes);
        ds4_gpu_qwen4_set_kv_forms(i, i, i);
        for (uint32_t at = 0, T; at < N; at += T) {
            T = N - at < 61 ? N - at : 61;
            ds4_gpu_tensor *kp = ds4_gpu_tensor_view(in[1], at * row[1] * 4, T * row[1] * 4), *vp = ds4_gpu_tensor_view(in[2], at * row[2] * 4, T * row[2] * 4);
            need(ds4_gpu_qwen4_attn_prep_tensor(NULL, NULL, k, v, NULL, NULL, NULL, kp, vp, NULL, NULL, pos3, base, size, g_q, g_k, g_iq,
                                                T, H, HKV, D, NROT, HI, DI, at, N, 1e7f, 1e-6f), "keys and values");
            ds4_gpu_tensor_free(kp); ds4_gpu_tensor_free(vp);
        }
        uint8_t *x = down(k, 0, bytes), *y = down(v, 0, bytes), *kx = down(c[i].k, 0, bytes), *vy = down(c[i].v, 0, bytes);
        verdict(!memcmp(x, kx, bytes) && !memcmp(y, vy, bytes), i ? "keys and values alone, same bits: 8 bits" : "keys and values alone, same bits: halves", 0);
        free(x); free(y); free(kx); free(vy); ds4_gpu_tensor_free(k); ds4_gpu_tensor_free(v);
    }

    /* attention: a token and a prompt, all the keys or a choice.  q and gate are those of the last call of feed */
    int32_t *sel = malloc((size_t)MOST * STRIDE * 4); uint32_t *n = malloc(MOST * 4);
    for (uint32_t T = 1; T <= 64; T *= 64) for (int sparse = 0; sparse < 2; sparse++) {
        const uint32_t at = N - T;
        for (int k = 0; k < FORMS; k++) feed(&c[k], in, at, T);
        for (uint32_t t = 0; t < T; t++) {
            const uint32_t blocks = (at + t + 1) / RATIO, skip = blocks - KB; uint32_t m = 0;
            for (uint32_t b = 0; b < KB; b++) for (uint32_t i = 0; i < RATIO; i++) sel[(uint64_t)t * STRIDE + m++] = (int32_t)((b < KB / 2 ? b : b + skip) * RATIO + i);
            for (uint32_t x = blocks * RATIO; x <= at + t; x++) sel[(uint64_t)t * STRIDE + m++] = (int32_t)x;
            n[t] = m;
        }
        ds4_gpu_tensor *gs = sparse ? up(sel, (uint64_t)T * STRIDE * 4) : NULL, *gn = sparse ? up(n, T * 4) : NULL;
        const uint64_t outs = (uint64_t)T * H * D;
        float *full = attend(&c[0], at, T, gs, gn, T == 1);
        for (int k = 1; k < FORMS; k++) {
            float *mine = attend(&c[k], at, T, gs, gn, T == 1), *again;
            double e = far(mine, full, outs); snprintf(what, sizeof what, "attention, %u tokens, %s: %s", T, sparse ? "a choice" : "all keys", form[k]); verdict(e < 0.02, what, e);
            if (T > 1) {                                    /* the kernel of the prompts against the one of the answers */
                setenv("DS4_QWEN4_NO_ATTN_MM", "1", 1); again = attend(&c[k], at, T, gs, gn, false); unsetenv("DS4_QWEN4_NO_ATTN_MM");
                e = far(mine, again, outs); verdict(e < 1e-3, "  tensor cores against FP32, the same cache", e);
            } else {
                again = attend(&c[k], at, T, gs, gn, false); e = far(mine, again, outs); verdict(e < 1e-5, "  keys in parts against a single pass", e);
            }
            free(again); free(mine);
        }
        free(full); ds4_gpu_tensor_free(gs); ds4_gpu_tensor_free(gn);
    }
    /* the prompts with both in 8 bits: every kernel of them, an even and an odd first position, the caches of the text above */
    for (int sparse = 0; sparse < 2; sparse++) for (uint32_t T = 256; T > 30; T = T == 256 ? 77 : T == 77 ? 31 : 0) {
        const uint32_t at = N - T;
        feed(&c[1], in, at, T);
        for (uint32_t t = 0; t < T; t++) {                  /* another choice for each token, some places after it */
            for (uint32_t i = 0; i < STRIDE; i++) sel[(uint64_t)t * STRIDE + i] = (int32_t)((i * 7919u + t * 31u) % N);
            n[t] = STRIDE - t % 40;
        }
        prompts(&c[1], at, T, sparse ? sel : NULL, n, T == 256 ? 10 : 0);
    }
    free(sel); free(n);
    ds4_gpu_qwen4_set_kv_forms(0, 0, 0);

    scores(32, 700, false); scores(77, 4099, false); scores(512, 8192, bench);
    if (bench) scores(2048, 61440, true);
    long_prompts();
    for (uint32_t T = 512; T <= 2048; T *= 2) norms(T, T == 512 ? 0 : T == 1024 ? 8 : 30);
    printf(failed ? "%d FAILED\n" : "all good\n", failed);
    return failed != 0;
}
