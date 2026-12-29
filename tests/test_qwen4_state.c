/* What a Qwen4 session remembers beside the model, on the CPU: no model, no card.  Nothing here changes a text, only its speed,
 * but for the best values kept for the next draw.  test_qwen4_state   (make test-qwen4-state) */
#include "../ds4.c"
static int failed;
static void verdict(bool good, const char *what) { printf("%-116s %s\n", what, good ? "ok" : "FAILED"); failed += !good; }

/* A text where a block of the draft lasts `block` and brings 1.6 tokens on average, a pass without it `bare`, more or less: they
 * bring the experts the text asks.  From pass 30 to pass 230: tokens for a second against the better of the two ways, on average
 * over 40 texts, each after one whose passes lasted `former`.  bares: passes without the draft among the first 30. */
static double texts(double former, double bare, double block, double *bares) {
    double sum = 0.0;
    uint32_t r = 5, pos = 0;
    *bares = 0.0;
    for (int k = 0; k < 40; k++) {
        qwen4_gate q;
        memset(&q, 0, sizeof(q));
        for (int half = 0; half < 2; half++) {
            const double pass = half ? bare : former;
            double t = 0.0, n = 0.0;
            pos += 1000;
            for (int i = 0; i < (half ? 230 : 600); i++) {
                r = r * 1103515245u + 12345u;
                const uint32_t x = (r >> 16) % 10u;
                const bool asked = qwen4_gate_ask(&q, pos);
                const uint32_t tokens = asked ? x < 6u ? 1u : x < 8u ? 2u : 3u : 1u;
                const double s = (asked ? block : pass) * (0.7 + 0.6 * ((r >> 20) % 101u) / 100.0);
                qwen4_gate_note(&q, asked, pos, tokens, s);
                pos += tokens;
                if (half && i < 30) *bares += !asked / 40.0;
                if (i >= 30) { t += s; n += tokens; }
            }
            if (half) sum += n / t / fmax(1.0 / bare, 1.6 / block);
        }
    }
    return sum / 40.0;
}
static void gate(void) {
    static const struct { double former, bare, block, least; const char *what; } c[] = {
        {20, 20, 25, 0.93, "as the former one, the draft is better"},      {20, 20, 45, 0.93, "as the former one, the draft is worse"},
        {24, 12, 30, 0.90, "quicker passes than the former one, the draft is worse"}, {12, 24, 30, 0.93, "slower passes than the former one, the draft is better"}};
    for (size_t i = 0; i < sizeof(c) / sizeof(c[0]); i++) {
        double bares;
        const double r = texts(1e-3 * c[i].former, 1e-3 * c[i].bare, 1e-3 * c[i].block, &bares);
        char line[160];
        snprintf(line, sizeof(line), "gate: %s: %.2f of the best speed, %.1f passes without it in 30", c[i].what, r, bares);
        verdict(r >= c[i].least, line);
    }
}
/* The best values of a draw know the penalty of the tokens of the last pass, and of no other. */
static void presence(void) {
    ds4_session s = {.checkpoint_valid = true};
    ds4_qwen4_gpu_graph *g = &s.qwen4_graph;
    ds4_session_begin_sampling(&s, 1.5f);
    for (int i = 0; i < 20; i++) token_vec_push(&s.checkpoint, 100 + i);
    const int block[2] = {118, 119};
    qwen4_late_know(g, block, 2);
    g->late_k = 20;
    ds4_session_note_output(&s, 118); ds4_session_note_output(&s, 119);
    verdict(g->late_k == 20, "presence: the tokens of the last block, the best values stay");
    ds4_session_note_output(&s, 118);
    verdict(g->late_k == 20, "presence: one of them again");
    ds4_session_note_output(&s, 115);
    verdict(g->late_k == 0, "presence: a token just before the block, never said to be written: they are chosen again");
    g->late_k = 20;
    ds4_session_note_output(&s, 7);
    verdict(g->late_k == 0, "presence: a token that is nowhere");
    token_vec_free(&s.checkpoint);
    free(s.presence_bias); free(s.presence_mask); free(s.penalized_logits);
}
/* Back inside the last block it is the same text; another one starts from nothing, wherever it is. */
static void proposals(void) {
    ds4_qwen4_gpu_graph g;
    memset(&g, 0, sizeof(g));
    g.mtpq = xcalloc(1, sizeof(*g.mtpq));
    g.keep_rows = 5; g.draft_gate.pos = g.mtpq->pos = 205; g.draft_gate.seen = 9;
    qwen4_proposals_back(&g, 205, 203);
    verdict(!g.keep_rows && g.draft_gate.pos == 203 && g.draft_gate.seen == 9 && g.mtpq->pos == 203, "back by two tokens: no block to go back to, the habits of the text stay");
    qwen4_proposals_back(&g, 300, 203);
    verdict(g.draft_gate.pos == 203, "back from a place the gate did not see: nothing changes");
    g.keep_rows = 5; g.late_on = g.before_on = true; g.mtpq->n = 7; g.mtpq->first = 190; g.mtpq->done = 200;
    qwen4_proposals_forget(&g);
    verdict(!g.keep_rows && !g.late_on && !g.before_on && !g.mtpq->n && !g.mtpq->done && g.draft_gate.pos == UINT32_MAX && g.mtpq->pos == UINT32_MAX, "another text at the same place: nothing is left");
    free(g.mtpq);
}
static void *stops(void *p) { qwen4_ple_prefetch *r = p; usleep(20000); r->ok = false; r->error = EIO; __atomic_store_n(&r->done, UINT32_MAX, __ATOMIC_RELEASE); return NULL; }
static void reader(void) {
    qwen4_ple_prefetch r = {.count = 4096, .ok = true, .done = 512};
    verdict(qwen4_ple_await(&r, 512), "n-grams: the rows of the first 512 tokens of 4096 are there");
    if (pthread_create(&r.thread, NULL, stops, &r)) { verdict(false, "thread"); return; }
    verdict(!qwen4_ple_await(&r, 1024), "n-grams: the reader stops before those of the next ones: they are not used");
    pthread_join(r.thread, NULL);
    r.ok = true;
    verdict(qwen4_ple_await(&r, 4096), "n-grams: all read");
}
/* A prompt read by passes that follow the disk: wherever each one stops, the chunks are those of passes as long as they can be. */
static uint32_t grid(uint32_t *at, uint32_t prompt, uint32_t C, uint32_t S, uint32_t first, uint32_t *r, bool *good) {
    ds4_qwen4_gpu_graph g = {.cap_tokens = C};
    uint32_t n = 0;
    for (uint32_t i = 0; i < prompt;) {
        uint32_t left = prompt - i, pass = left <= C ? left : left < S ? left : S;
        if (first && !i) pass = first;
        else if (first) {
            qwen4_ple_prefetch p = {.count = pass, .step = first, .past = left - pass};
            *r = *r * 1103515245u + 12345u;
            const uint32_t seen = *r % 3u ? 1u + (*r >> 16) % pass : pass;
            pass = qwen4_ple_goal(&p, seen);
            *good = *good && pass && pass <= p.count && (pass == p.count || (pass % first == 0 && left - pass >= first));
        }
        for (uint32_t done = 0; done < pass;) {
            const uint32_t c = pass <= C ? pass : qwen4_major_chunk(&g, pass - done);
            at[n++] = c;
            done += c;
        }
        i += pass;
    }
    return n;
}
static void passes(void) {
    uint32_t a[600], b[600], r = 9;
    bool good = true, same = true;
    for (int k = 0; k < 20000; k++) {
        r = r * 1103515245u + 12345u;
        const uint32_t C = 256u << (k % 3), S = k % 5 ? 8192u : 6144u, first = C > 1024u || k % 2 ? 2048u : 1024u;
        const uint32_t prompt = first + 2048u + (r >> 16) % (k % 7 ? 9000u : 60000u);
        const uint32_t n = grid(a, prompt, C, S, first, &r, &good), m = grid(b, prompt, C, S, first, &r, &good);
        same = same && n == m && !memcmp(a, b, n * sizeof(a[0]));
        if (prompt <= S) same = same && grid(b, prompt, C, S, 0, &r, &good) == n && !memcmp(a, b, n * sizeof(a[0]));
    }
    verdict(good, "passes that follow the disk: whole chunks, never a short one left for the end");
    verdict(same, "passes that follow the disk: the same chunks however fast it is, those of a single pass, 20000 prompts");
}
/* Prompts borrow their scratch from the places of experts: a pass that does not borrow has its rows in the graph, whatever its size. */
static void scratch(void) {
#ifdef DS4_HAS_QWEN4_PACKED
    const bool lends = g_qwen4_lends; const uint32_t own = g_qwen4_own;
    static const uint32_t owns[] = {8u, 128u};
    uint32_t short_of = 0u, more = 0u, at = 0u;
    for (int k = 0; k < 4; k++) for (uint32_t cap = 1; cap <= 2048u; cap++) {
        g_qwen4_lends = k > 1; g_qwen4_own = owns[k & 1];
        const uint32_t rows = qwen4_scratch_rows(cap);
        for (uint32_t T = 1; T <= cap; T++) if ((!g_qwen4_lends || !qwen4_scratch_borrows(false, T)) && T > rows) { if (!short_of++) at = cap; }
        more += rows > cap || (g_qwen4_lends && rows > g_qwen4_own);
    }
    g_qwen4_lends = lends; g_qwen4_own = own;
    char line[160];
    snprintf(line, sizeof(line), "scratch: a pass that does not borrow has its rows (%u do not, the first in a graph of %u tokens)", short_of, at);
    verdict(!short_of, line);
    verdict(!more, "scratch: no more rows than the graph has tokens, or than was counted");
#endif
}
int main(void) {
    g_ds4_shape = DS4_SHAPE_QWEN4_35B;
    gate(); presence(); proposals(); reader(); passes(); scratch();
    printf(failed ? "%d FAILED\n" : "all good\n", failed);
    return failed != 0;
}
