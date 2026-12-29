/* Qwen4 with a model: logits after forced tokens (to compare with another program), and the same text with and without
 * the draft.  test_qwen4_run MODEL CTX CHUNK DRAFT|- OUT FORCED TEXT...
 * FORCED: a file of lines "prompt ids | forced ids", or -.  OUT receives the 40 best log-probabilities before each forced token:
 * nothing is compared here, whoever reads OUT does it.
 * LOGITS=file: every logit before each forced token as well, 248320 floats a position, nothing else in the file.
 * SESSION=1: the first text again from a session written to a file, and a file of another precision of K and V refused.
 * SMALL=1: sessions of 12 to 200 tokens beside the long one, whose logits are the same bits.
 * TEXT: the text itself, or @file.
 * WAYS=n: the first n of greedy, sampled, greedy and sampled with a presence penalty. */
#include "../ds4.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static char err[256]; static int last;      /* tokens of the last call */
static float presence;
static int generate(ds4_session *s, ds4_engine *e, const ds4_tokens *p, float temp, uint64_t seed, int draft, int n, int *out, double *speed) {
    if (ds4_session_sync(s, p, err, sizeof(err))) { printf("sync: %s\n", err); return -1; }
    ds4_session_begin_sampling(s, presence);
    const double t0 = now();
    int k = 0, stop = 0;
    while (k < n && !stop) {
        const int t = ds4_session_sample(s, temp, 20, 0.95f, 0.0f, &seed);
        int got[17] = {t}, m = 1;
        if (draft) m = ds4_session_eval_speculative(s, t, n - k, ds4_token_eos(e), temp, 20, 0.95f, 0.0f, &seed, got, 17, err, sizeof(err));
        else if (ds4_session_eval(s, t, err, sizeof(err))) m = -1;
        if (m < 1) { printf("decode: %s\n", err); return -1; }
        last = m;
        for (int i = 0; i < m && !stop; i++) { out[k++] = got[i]; ds4_session_note_output(s, got[i]); stop = got[i] == ds4_token_eos(e); }
    }
    *speed = k / (now() - t0);
    ds4_session_end_sampling(s);
    return k;
}
int ds4_session_qwen4_verify_test(ds4_session *s, const int *tok, int T, int rows, float *out);
void ds4_gpu_spans_count(uint64_t *captures, uint64_t *replays);
enum { V = 248320, STEPS = 136 };
static double kl(const float *a, const float *b, double *gap) {              /* of b from a, and the largest difference */
    double ma = -1e30, mb = -1e30, za = 0, zb = 0, d = 0; *gap = 0;
    for (int i = 0; i < V; i++) { if (a[i] > ma) ma = a[i]; if (b[i] > mb) mb = b[i]; if (fabs((double)a[i] - b[i]) > *gap) *gap = fabs((double)a[i] - b[i]); }
    for (int i = 0; i < V; i++) { za += exp(a[i] - ma); zb += exp(b[i] - mb); }
    for (int i = 0; i < V; i++) { const double la = a[i] - ma - log(za), lb = b[i] - mb - log(zb); d += exp(la) * (la - lb); }
    return d;
}
static int best(const float *x) { int a = 0; for (int i = 1; i < V; i++) if (x[i] > x[a]) a = i; return a; }
/* The same forced tokens one by one, then by blocks: every length of 2 to 8 with every number of kept tokens, 35 couples in
 * an order that mixes them.  The same logits in every row, and in the pass that follows, which starts from what was kept. */
static int blocks(ds4_session *s, const ds4_tokens *p, const int *tok, int n) {
    enum { COUPLES = 35 };
    float *one = malloc((size_t)n * V * 4), *row = malloc((size_t)8 * V * 4);
    double worst[9] = {0}, gap[9] = {0}, after[9][9] = {{0}}, all = 0; int seen[9] = {0}, done[9][9] = {{0}}, first = 0, count = 0, rc = 1;
    int couple[COUPLES][2], c = 0, i = 0, T0 = 0, keep0 = 0;
    for (int T = 2; T < 9; T++) for (int k = 1; k <= T; k++) { couple[c][0] = T; couple[c++][1] = k; }
    snprintf(err, sizeof(err), "the prompt");
    ds4_session_rewind(s, 0);
    if (!one || !row || n < 10 || ds4_session_sync(s, p, err, sizeof(err))) goto end;
    for (int j = 0; j < n; j++) { if (ds4_session_eval(s, tok[j], err, sizeof(err))) goto end; ds4_session_copy_logits(s, one + (size_t)j * V, V); }
    ds4_session_rewind(s, 0);
    if (ds4_session_sync(s, p, err, sizeof(err))) goto end;
    for (c = 0; c <= COUPLES;) {
        const int T = c < COUPLES ? couple[c * 12 % COUPLES][0] : 1, keep = c < COUPLES ? couple[c * 12 % COUPLES][1] : 1;
        const int alone = T == 1 || i + T >= n;              /* the end of the text or of the couples: one plain pass after the last block */
        if (alone) { if (ds4_session_eval(s, tok[i], err, sizeof(err))) goto end; ds4_session_copy_logits(s, row, V); }
        else if (ds4_session_qwen4_verify_test(s, tok + i, T, keep, row)) { snprintf(err, sizeof(err), "block of %d, %d kept", T, keep); goto end; }
        for (int k = 0; k < (alone ? 1 : T); k++) {
            const float *x = one + (size_t)(i + k) * V, *y = row + (size_t)k * V; const int t = alone ? 1 : T;
            double g; const double d = kl(x, y, &g);
            all += d; count++; seen[t]++; first += best(x) == best(y);
            if (!(d <= worst[t])) worst[t] = d;
            if (!(g <= gap[t])) gap[t] = g;
            if (T0 && !(d <= after[T0][keep0])) after[T0][keep0] = d;
        }
        if (T == 1) break;
        if (alone) {                                         /* again from the prompt, for the couples that are left */
            ds4_session_rewind(s, 0); if (ds4_session_sync(s, p, err, sizeof(err))) goto end;
            i = T0 = keep0 = 0; continue;
        }
        done[T][keep]++; T0 = T; keep0 = keep; i += keep; c++;
    }
    { double top = 0; int couples = 0;
      for (int T = 1; T < 9; T++) if (seen[T]) { printf("  block of %d: %d rows, worst KL %.2e, largest gap %.2e\n", T, seen[T], worst[T], gap[T]); if (!(worst[T] <= top)) top = worst[T]; }
      for (int T = 2; T < 9; T++) { printf("  after a block of %d, worst KL with 1 to %d kept:", T, T); for (int k = 1; k <= T; k++) { printf(" %.1e", after[T][k]); couples += done[T][k] > 0; } printf("\n"); }
      rc = !(top <= 1e-4) || couples != COUPLES;
      printf("blocks against one by one: %d of %d couples, mean KL %.2e, worst %.2e, first word the same %d of %d %s\n", couples, (int)COUPLES, all / count, top, first, count, rc ? "DIFFERENT" : "ok"); }
    free(one); free(row); return rc;
end:
    printf("blocks: %s: DIFFERENT\n", err);
    free(one); free(row); return 1;
}
/* n greedy tokens one by one, and the logits after them */
static int walk(ds4_session *s, int *out, int n, float *logits) {
    uint64_t seed = 1;
    for (int i = 0; i < n; i++) { out[i] = ds4_session_sample(s, 0.0f, 0, 1.0f, 0.0f, &seed); if (ds4_session_eval(s, out[i], err, sizeof(err))) return 0; }
    return ds4_session_copy_logits(s, logits, V) == V;
}
/* The session goes to a file in the middle of a text and of a block of 4, comes back, and goes on with the same bits. */
static int session_file(ds4_session *s, const ds4_tokens *p) {
    enum { HEAD = 37, TAIL = 40 };
    static float before[V], end[V], back[V], again[V]; static int head[HEAD], one[TAIL], two[TAIL];
    FILE *f = tmpfile(); int rc = 1;
    ds4_session_rewind(s, 0);
    if (!f || ds4_session_sync(s, p, err, sizeof(err)) || !walk(s, head, HEAD, before) || ds4_session_save_payload(s, f, err, sizeof(err))) goto end;
    const long bytes = ftell(f);
    if (bytes <= 0 || !walk(s, one, TAIL, end)) goto end;
    ds4_session_rewind(s, 0); rewind(f);
    if (ds4_session_load_payload(s, f, (uint64_t)bytes, err, sizeof(err)) || ds4_session_copy_logits(s, back, V) != V || !walk(s, two, TAIL, again)) goto end;
    const int same = !memcmp(before, back, sizeof(back)) && !memcmp(one, two, sizeof(one)) && !memcmp(end, again, sizeof(end));
    printf("session: %.1f MiB written at %d tokens, read again, %d more tokens %s\n", bytes / 1048576.0, p->len + HEAD, TAIL, same ? "with the same bits ok" : "DIFFERENT");
    const char *both = getenv("DS4_QWEN4_KV_FP16"), *name = both && atoi(both) > 0 ? "DS4_QWEN4_KV_FP16" : "DS4_QWEN4_K_FP16", *old = getenv(name);
    char kept[32]; snprintf(kept, sizeof(kept), "%s", old ? old : "");
    if (old && atoi(old) > 0) unsetenv(name); else setenv(name, "1", 1);
    rewind(f); err[0] = 0;
    const int refused = ds4_session_load_payload(s, f, (uint64_t)bytes, err, sizeof(err)) != 0 && strstr(err, "precision") != NULL;
    if (old) setenv(name, kept, 1); else unsetenv(name);
    printf("session of another precision: %s (%s)\n", refused ? "refused ok" : "NOT REFUSED", err);
    rc = !same + !refused; err[0] = 0;
end:
    if (err[0]) printf("session: cannot go on: %s\n", err);
    if (f) fclose(f);
    return rc;
}
/* A line of FORCED: ids of the vocabulary, one bar between the two parts, nothing else. */
static const char *forced_line(char *line, ds4_tokens *p, ds4_tokens *q) {
    int after = 0;
    for (char *x = strtok(line, " \r\n"); x; x = strtok(NULL, " \r\n")) {
        char *end; const long id = strtol(x, &end, 10);
        if (!strcmp(x, "|")) { if (after++) return "two bars"; }
        else if (end == x || *end || id < 0 || id >= V) return "a field is not a token";
        else ds4_tokens_push(after ? q : p, (int)id);
    }
    return !after ? "no bar" : !p->len ? "no prompt" : !q->len ? "no forced token" : NULL;
}
/* Graphs of a few tokens, down to less than the rows a long session keeps when prompts borrow their scratch: the start of `text`, one
 * token more, and the same with the long session. */
static int small_sessions(ds4_engine *e, ds4_session *s, const char *text) {
    static const int size[] = {12, 60, 100, 128, 200};
    static float a[2][V], b[2][V]; int bad = 0;
    ds4_tokens all = {0}; ds4_chat_begin(e, &all); ds4_chat_append_message(e, &all, "user", text);
    for (size_t i = 0; i < sizeof(size) / sizeof(size[0]); i++) {
        const int n = size[i] - 2; ds4_session *few = NULL; ds4_tokens p = {0}; int lost = 0;
        if (all.len <= n) { printf("small: %d tokens of text, %d needed FAILED\n", all.len, n + 1); bad++; break; }
        for (int k = 0; k < n; k++) ds4_tokens_push(&p, all.v[k]);
        if (ds4_session_create(&few, e, size[i])) { printf("small: no session of %d tokens FAILED\n", size[i]); bad++; ds4_tokens_free(&p); continue; }
        ds4_session_rewind(s, 0);
        bool ok = true;
        for (int w = 0; w < 2 && ok; w++) {
            ds4_session *const x = w ? s : few;
            ok = !ds4_session_sync(x, &p, err, sizeof(err)) && ds4_session_copy_logits(x, w ? b[0] : a[0], V) == V &&
                 !ds4_session_eval(x, all.v[n], err, sizeof(err)) && ds4_session_copy_logits(x, w ? b[1] : a[1], V) == V;
        }
        for (int k = 0; k < V; k++) lost += !isfinite(a[0][k]) || !isfinite(a[1][k]);
        const bool same = ok && !lost && !memcmp(a, b, sizeof(a));
        printf("small: a session of %d tokens, %d read and one more: %s\n", size[i], n, !ok ? err : lost ? "logits that are not numbers FAILED" : same ? "the bits of the long one ok" : "other bits FAILED");
        bad += !same; ds4_session_free(few); ds4_tokens_free(&p);
    }
    ds4_tokens_free(&all);
    return bad;
}
static char *text_of(char *arg) {                            /* @file: what is in it */
    if (*arg != '@') return arg;
    FILE *f = fopen(arg + 1, "rb"); char *t = NULL; long n = 0;
    if (f && !fseek(f, 0, SEEK_END) && (n = ftell(f)) > 0 && (t = malloc((size_t)n + 1)) && !fseek(f, 0, SEEK_SET) && fread(t, 1, (size_t)n, f) == (size_t)n) t[n] = 0;
    else { printf("cannot read %s\n", arg + 1); exit(1); }
    fclose(f); return t;
}
int main(int argc, char **argv) {
    if (argc < 7) return 2;
    for (int i = 7; i < argc; i++) argv[i] = text_of(argv[i]);
    /* what cannot be read or written says it now, not after a load, and never passes for a test that went well */
    const int forced = strcmp(argv[6], "-") != 0; int checked = 0, written = 0;
    FILE *f = forced ? fopen(argv[6], "r") : NULL, *w = f ? fopen(argv[5], "w") : NULL;
    if (forced && !w) { printf("cannot open %s\n", f ? argv[5] : argv[6]); return 1; }
    if (f) {                                                 /* all the lines, before the load */
        static char line[1 << 20]; int n = 0;
        while (fgets(line, sizeof(line), f)) {
            ds4_tokens p = {0}, q = {0}; n++;
            const char *const wrong = !strchr(line, '\n') && !feof(f) ? "too long" : line[strspn(line, " \r\n")] ? forced_line(line, &p, &q) : "empty";
            if (wrong) { printf("%s, line %d: %s\n", argv[6], n, wrong); return 1; }
            ds4_tokens_free(&p); ds4_tokens_free(&q);
        }
        if (!n || ferror(f)) { printf("no forced token in %s\n", argv[6]); return 1; }
        rewind(f);
    }
    ds4_engine_options o = {.model_path = argv[1], .backend = DS4_BACKEND_CUDA, .context_size = atoi(argv[2]), .prefill_chunk = (uint32_t)atoi(argv[3]),
                            .mtp_path = strcmp(argv[4], "-") ? argv[4] : NULL, .mtp_draft_tokens = 1, .placement_session_count_hint = 1,
                            .ngrams_in_ram = getenv("NGRAMS") && !strcmp(getenv("NGRAMS"), "ram")};
    ds4_engine *e; ds4_session *s; int bad = 0;
    if (ds4_engine_open(&e, &o) || ds4_session_create(&s, e, atoi(argv[2]))) { printf("cannot open\n"); return 1; }
    if (getenv("SMALL") && atoi(getenv("SMALL")) > 0 && argc > 7) {
        bad = small_sessions(e, s, argv[7]);
        printf(bad ? "%d FAILED\n" : "all good\n", bad); ds4_session_free(s); ds4_engine_close(e);
        return bad != 0;
    }
    const char *whole = getenv("LOGITS"); FILE *z = w && whole && *whole ? fopen(whole, "wb") : NULL;
    static float every[V];
    if (w && whole && *whole && !z) { printf("cannot open %s\n", whole); return 1; }
    if (f && w) {
        static char line[1 << 20]; int texts = 0, all = 0, lost_words = 0; long lost_logits = 0;
        while (fgets(line, sizeof(line), f)) {
            ds4_tokens p = {0}, q = {0};
            if (forced_line(line, &p, &q)) { printf("%s changed\n", argv[6]); return 1; }
            ds4_session_rewind(s, 0);
            if (ds4_session_sync(s, &p, err, sizeof(err))) { printf("sync: %s\n", err); return 1; }
            for (int i = 0; i < q.len; i++) {
                ds4_token_score b[40]; const int n = ds4_session_top_logprobs(s, b, 40);
                for (int k = 0; k < n; k++) { if (b[k].id < 0 || !isfinite(b[k].logprob)) lost_words++; fprintf(w, "%d:%.6f ", b[k].id, b[k].logprob); }
                if (n < 40) lost_words++;
                fprintf(w, "\n");
                if (ds4_session_copy_logits(s, every, V) != V) { printf("cannot read the logits\n"); return 1; }
                for (int k = 0; k < V; k++) if (!isfinite(every[k])) lost_logits++;
                if (z && fwrite(every, 4, V, z) != V) { printf("cannot write %s\n", whole); return 1; }
                if (ds4_session_eval(s, q.v[i], err, sizeof(err))) { printf("eval: %s\n", err); return 1; }
            }
            texts++; all += q.len; ds4_tokens_free(&p); ds4_tokens_free(&q);
        }
        printf("forced: %d tokens in %d texts written, not compared here\n", all, texts);
        if (lost_logits) { printf("%ld logits are not numbers\n", lost_logits); bad++; }
        if (lost_words) { printf("%d log-probabilities are not numbers, or missing\n", lost_words); bad++; }
        written = all;
        if (z && fclose(z)) { printf("cannot write %s\n", whole); return 1; }
        const int lost = ferror(f) | ferror(w);
        if (fclose(w) | fclose(f) | lost) { printf("cannot write %s, or read %s\n", argv[5], argv[6]); return 1; }
    }
    if (getenv("PREFILL_ONLY") && atoi(getenv("PREFILL_ONLY")) > 0) {      /* reads each text, twice: the first one prepares buffers */
        int read = 0;
        for (int i = 7; i < argc; i++) for (int k = 0; k < 2; k++) {
            ds4_tokens p = {0}; ds4_chat_begin(e, &p); ds4_chat_append_message(e, &p, "user", argv[i]); ds4_chat_append_assistant_prefix(e, &p, DS4_THINK_NONE);
            ds4_session_rewind(s, 0);
            const double t0 = now(); const int failed = ds4_session_sync(s, &p, err, sizeof(err)); const double t = now() - t0; const int at = ds4_session_pos(s);
            printf("read text %d, time %d: %d tokens of %d in %.3f s, %.0f tok/s %s\n", i - 6, k + 1, at, p.len, t, at / t, !failed && at == p.len ? "ok" : "NOT READ");
            bad += failed || at != p.len; read++; ds4_tokens_free(&p);
        }
        if (!read) { printf("no text to read\n"); bad++; }
        ds4_session_free(s); ds4_engine_close(e);
        return bad != 0;
    }
    const int ways = getenv("WAYS") ? atoi(getenv("WAYS")) : 4;
    enum { N = 200 }; static int a[N + 16], b[N + 16];
    for (int i = 7; i < argc && o.mtp_path; i++) for (int way = 0; way < ways; way++) {
        const int hot = way & 1; presence = way & 2 ? 1.5f : 0.0f;       /* the way a server is asked by default */
        ds4_tokens p = {0}; ds4_chat_begin(e, &p); ds4_chat_append_message(e, &p, "user", argv[i]); ds4_chat_append_assistant_prefix(e, &p, DS4_THINK_NONE);
        double va = 0, vb = 0; ds4_session_rewind(s, 0);
        const int n = generate(s, e, &p, hot, 41, 0, N, a, &va); ds4_session_rewind(s, 0);
        const int m = generate(s, e, &p, hot, 41, 1, N, b, &vb);
        int k = 0; while (k < n && k < m && a[k] == b[k]) k++;
        printf("text %d T=%d presence %.1f: %d tokens, %d with the draft, the same up to %d, %.1f and %.1f tok/s %s\n", i - 6, hot, presence, n, m, k, va, vb, k != n || k != m ? "DIFFERENT" : n < 20 ? "TOO SHORT" : "ok");
        { uint32_t h = 2166136261u; for (int j = 0; j < n; j++) h = (h ^ (uint32_t)a[j]) * 16777619u; printf("  words of text %d, T=%d, presence %.1f: %08x\n", i - 6, hot, presence, h); }   /* to compare two runs */
        if (k < n && k < m) {                                /* how close were the two words? */
            ds4_tokens t = {0}; ds4_token_score q[40]; double pa = -99, pb = -99;
            for (int j = 0; j < p.len + k; j++) ds4_tokens_push(&t, j < p.len ? p.v[j] : a[j - p.len]);
            ds4_session_rewind(s, 0); if (ds4_session_sync(s, &t, err, sizeof(err))) return 1;
            const int c = ds4_session_top_logprobs(s, q, 40); for (int j = 0; j < c; j++) { if (q[j].id == a[k]) pa = q[j].logprob; if (q[j].id == b[k]) pb = q[j].logprob; }
            printf("  first difference: log-probabilities %.3f and %.3f, best %.3f\n", pa, pb, q[0].logprob); ds4_tokens_free(&t);
        }
        bad += n < 20 || k != n || k != m; checked++;
        /* a block cut in the middle: the same logits as without it */
        if (!way && m > 40 && last > 1 && k == n && k == m) {
            static float x[248320], y[248320]; const int at = ds4_session_pos(s) - 1;
            ds4_session_rewind(s, at); ds4_session_copy_logits(s, x, 248320);
            ds4_session_rewind(s, 0); if (ds4_session_sync(s, &p, err, sizeof(err))) return 1;     /* the same words one by one, by the same kernels */
            for (int j = 0; j < at - p.len; j++) if (ds4_session_eval(s, b[j], err, sizeof(err))) return 1;
            ds4_session_copy_logits(s, y, 248320); double d = 0; int ix = 0, iy = 0;
            for (int j = 0; j < 248320; j++) { const double z = x[j] > y[j] ? x[j] - y[j] : y[j] - x[j]; if (z > d) d = z; if (x[j] > x[ix]) ix = j; if (y[j] > y[iy]) iy = j; }
            printf("  one token back: first word %s, largest gap of a logit %.2e\n", ix == iy ? "the same" : "DIFFERENT", d); bad += ix != iy || d > 1e-3;
        }
        if (!way && n > 20) bad += blocks(s, &p, a, n < STEPS ? n : STEPS);
        ds4_tokens_free(&p);
    }
    if (argc > 7 && getenv("SESSION") && atoi(getenv("SESSION")) > 0) {
        ds4_tokens p = {0}; ds4_chat_begin(e, &p); ds4_chat_append_message(e, &p, "user", argv[7]); ds4_chat_append_assistant_prefix(e, &p, DS4_THINK_NONE);
        bad += session_file(s, &p); checked++; ds4_tokens_free(&p);
    }
    { uint64_t c, r; ds4_gpu_spans_count(&c, &r); printf("graphs: %llu captured, %llu replayed\n", (unsigned long long)c, (unsigned long long)r); }
    ds4_session_free(s); ds4_engine_close(e);
    if (!checked && !written) { printf("NOTHING CHECKED: no forced token, and no text with a draft\n"); return 1; }
    if (bad) printf("%d DIFFERENT\n", bad);
    else if (!checked) printf("written, nothing compared\n");
    else printf("all good: %d comparisons\n", checked);
    return bad != 0;
}
