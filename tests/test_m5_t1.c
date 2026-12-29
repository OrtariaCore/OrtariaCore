/* Short CUDA integration check, one model load and one session.
 * Run with the environment of scripts/serve-256k.sh. */
#include "ds4.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const struct { const char *name, *depth; int gpu, lookup; } modes[] = {
    {"d0", NULL, 0, 0}, {"current", NULL, 0, 0}, {"gpu", NULL, 1, 0},
    {"d1", "1", 0, 0}, {"d2", "2", 0, 0}, {"auto", "auto", 0, 0},
    {"lookup", NULL, 0, 1}, {"all", "auto", 1, 1}, {"gpu-d2", "2", 1, 0},
    {"conf", "conf", 1, 0}, {"draw", "conf", 1, 0}
};
static const char *prompts[] = {
    "The first snow fell on the harbor just before dawn. The captain opened the envelope and",
    "def square(x):\n    return x * x\n\ndef cube(x):\n    return x * x * x\n\ndef fourth_power(x):\n",
    "Ref A | Paris | stock 120 | livraison mardi | prix 250 EUR\n"
    "Ref B | Paris | stock 120 | livraison mardi | prix 250 EUR\n"
    "Ref C | Paris | stock 120 | livraison mardi | prix 250 EUR\n"
    "Ref D | Paris | stock 120 | livraison mardi | prix 250 EUR\n"
    "Ref E | Paris | stock 120 | livraison mardi"
};
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
static char err[512];
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d %s: %s\n", __LINE__, #x, err); exit(1); } } while (0)

int main(int argc, char **argv) {
    CHECK(argc == 2);
    setbuf(stdout, NULL);
    ds4_engine_options opt = { .model_path = argv[1], .backend = DS4_BACKEND_CUDA,
        .context_size = 262144, .placement_ctx_hint = 262144, .mtp_draft_tokens = 2,
        .mtp_margin = 3, .glm_mtp = true, .glm_mtp_timing = true,
        .ssd_streaming = true, .ssd_streaming_cache_experts = 6500 };
    ds4_engine *e = NULL;
    ds4_session *s = NULL;
    CHECK(!ds4_engine_open(&e, &opt));
    CHECK(!ds4_session_create(&s, e, opt.context_size));
    int V = ds4_engine_vocab_size(e);
    float *ref = malloc(V * sizeof(float)), *out = malloc(V * sizeof(float));
    CHECK(ref && out);
    enum { N = 96 };
    int ids[N];
    uint64_t states[N];
    for (int timed = 0; timed <= 1; timed++) {
        if (timed) puts("EXACT PASS; quick timing starts");
        for (int p = 0; p < 3; p++) {
            ds4_tokens prompt = {0};
            ds4_tokenize_text(e, prompts[p], &prompt);
            for (int temp = timed; temp <= 1; temp++) {
                uint64_t seed = 24681357 + p;
                for (unsigned m = 0; m < sizeof modes / sizeof *modes; m++) {
                    if (!temp && (m == 3 || m == 4 || m == 5 || m == 8 || m == 10)) continue;
                    unsetenv("DS4_M5_GPU_SAMPLE");
                    unsetenv("DS4_M5_T1_DEPTH");
                    unsetenv("DS4_M5_T0_DEPTH");
                    unsetenv("DS4_M5_LOOKUP");
                    setenv("DS4_M5_DRAFT_DRAW", m == 10 ? "1" : "0", 1);
                    if (modes[m].gpu) setenv("DS4_M5_GPU_SAMPLE", "1", 1);
                    if (modes[m].depth) setenv("DS4_M5_T1_DEPTH", modes[m].depth, 1);
                    if (m == 9) setenv("DS4_M5_T0_DEPTH", "conf", 1);
                    if (modes[m].lookup) setenv("DS4_M5_LOOKUP", "1", 1);
                    if (!timed) setenv("DS4_M5_MTP_LOG", "1", 1);
                    else unsetenv("DS4_M5_MTP_LOG");
                    printf("%s p=%d T=%d seed=%llu mode=%s ", timed ? "TIME" : "CHECK", p, temp,
                           (unsigned long long)seed, modes[m].name);
                    ds4_session_invalidate(s);
                    CHECK(!ds4_session_sync(s, &prompt, err, sizeof err));
                    uint64_t rng = seed;
                    int cycles = 0;
                    double start = now();
                    for (int i = 0; i < N;) {
                        int first = ds4_session_sample(s, temp, 0, 1, .005f, &rng);
                        CHECK(first >= 0);
                        int tokens[4] = {first}, n = 1;
                        if (!m) CHECK(!ds4_session_eval(s, first, err, sizeof err));
                        else n = ds4_session_eval_speculative(s, first, N-i, ds4_token_eos(e), temp,
                                    0, 1, .005f, &rng, tokens, 4, err, sizeof err);
                        CHECK(n > 0 && n <= N-i);
                        for (int j = 0; j < n; ++j) {
                            if (!m) { ids[i+j] = tokens[j]; states[i+j] = rng; }
                            if (ids[i+j] != tokens[j])
                                fprintf(stderr, "mismatch i=%d ref=%d got=%d\n", i+j, ids[i+j], tokens[j]);
                            CHECK(ids[i+j] == tokens[j]);
                        }
                        i += n;
                        CHECK(rng == states[i-1]);
                        cycles++;
                    }
                    double dt = now() - start;
                    CHECK(ds4_session_pos(s) == prompt.len + N);
                    if (!timed) {
                        ds4_session_snapshot snap = {0};
                        bool save = p == 0 && m == 7;
                        if (save) CHECK(!ds4_session_save_snapshot(s, &snap, err, sizeof err));
                        // Switch sampling settings on a live row, before any
                        // explicit copy. Exercise fallback near min_p=1.
                        uint64_t ra = seed, rb = seed;
                        int near = ds4_session_sample(s, 1, 0, 1, .98f, &ra);
                        ds4_token_score top;
                        CHECK(ds4_session_top_logprobs(s, &top, 1) == 1);
                        CHECK(ds4_session_copy_logits(s, out, V) == V);
                        if (!m) memcpy(ref, out, V * sizeof(float));
                        CHECK(!memcmp(ref, out, V * sizeof(float)));
                        CHECK(top.logit == ref[top.id]);
                        CHECK(near == ds4_sample_logits(ref, V, 1, 0, 1, .98f, &rb) && ra == rb);
                        if (save) {
                            ds4_session_invalidate(s);
                            CHECK(!ds4_session_load_snapshot(s, &snap, err, sizeof err));
                            CHECK(ds4_session_copy_logits(s, out, V) == V);
                            CHECK(!memcmp(ref, out, V * sizeof(float)));
                            ds4_session_snapshot_free(&snap);
                        }
                    }
                    printf("cycles=%d rng=%llu", cycles, (unsigned long long)rng);
                    if (timed) printf(" tok/s=%.2f", N / dt);
                    puts(" OK");
                }
            }
            ds4_tokens_free(&prompt);
        }
    }
    free(ref); free(out);
    ds4_session_free(s);
    ds4_engine_close(e);
}
