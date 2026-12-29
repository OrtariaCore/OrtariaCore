/* The draw with top_k and top_p, without a card: the list and the whole row give the same word, and the words follow
 * the shares of the reference sampler (its rule, written again here in double). */
#include <assert.h>
#include <stdio.h>
#include <stdint.h>
typedef struct ds4_gpu_tensor ds4_gpu_tensor;
#include "ds4_m5_sample.h"

static uint64_t state = 88172645463325252ull;
static uint32_t draw(void) { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return (uint32_t)(state >> 32); }
static float unit(void) { return (draw() >> 8) / 16777216.0f; }
enum { V = 3000 };

/* What the kernels of the card do. */
static void list(const float *x, const m5_rule *r, ds4_m5_candidates *c) {
    float m = -INFINITY;
    memset(c, 0, sizeof(*c));
    for (int i = 0; i < V; i++) { if (!isfinite(x[i])) return; if (x[i] > m) m = x[i]; }
    double mass[256] = { 0 };
    unsigned count[256] = { 0 }, n = 0, b;
    for (int i = 0; i < V; i++) { const float d = (m - x[i]) * (16.0f / r->temp); b = d < 255 ? (unsigned)d : 255; mass[b] += expf((x[i] - m) / r->temp); count[b]++; }
    double sum = 0, lo = -1, hi = 0;
    for (b = 0; b < 256; b++) {
        if (r->k && n + count[b] > (unsigned)r->k) {
            const double part = r->k - n;
            hi = sum + fmin(part * exp(-(double)b / 16) * 1.00001, mass[b]);
            lo = sum + (b < 255 ? part * exp(-(double)(b + 1) / 16) * .99999 : 0);
            break;
        }
        sum += mass[b]; n += count[b];
    }
    if (lo < 0) lo = hi = sum;
    const bool all_k = r->k && r->k <= DS4_M5_SAMPLE_CAP / 4 && r->p < 1;
    bool whole = true;
    sum = 0; n = 0;
    for (b = 0; b < 255; b++) {
        sum += mass[b]; n += count[b];
        if (r->k && n >= (unsigned)r->k) break;
        if (!all_k && r->p < 1 && sum >= r->p * hi * 1.0001) { whole = false; break; }
    }
    c->whole = whole; c->mass[0] = (float)lo; c->mass[1] = (float)hi;
    const double gap = all_k ? 0 : r->gap;
    n = 0;
    for (int i = 0; i < V; i++) {
        const float d = (m - x[i]) * (16.0f / r->temp);
        if ((gap > 0 && (double)m - x[i] > gap) || (d < 255 ? (unsigned)d : 255) > b) continue;
        if (n < DS4_M5_SAMPLE_CAP) { c->ids[n] = i; c->logits[n] = x[i]; }
        n++;
    }
    c->count = n <= DS4_M5_SAMPLE_CAP ? n : 0;
}
/* sample_top_p_min_p, its shares only. */
static void shares(const float *x, const m5_rule *r, double *q) {
    static m5_word v[V];
    float m = -INFINITY;
    int n = 0, kept = 0;
    double sum = 0, cum = 0;
    for (int i = 0; i < V; i++) if (isfinite(x[i]) && x[i] > m) m = x[i];
    for (int i = 0; i < V; i++) if (isfinite(x[i])) v[n++] = (m5_word){ x[i], expf((x[i] - m) / r->temp), i, 0 };
    qsort(v, n, sizeof(v[0]), m5_word_order);
    if (r->k && n > r->k) n = r->k;
    for (int i = 0; i < n; i++) sum += v[i].w;
    for (; kept < n; kept++) {
        if (kept && v[kept].w < r->min_p) break;
        cum += v[kept].w;
        if (r->p < 1 && cum >= (double)r->p * sum) { kept++; break; }
    }
    memset(q, 0, V * sizeof(*q));
    for (int i = 0; i < kept; i++) q[v[i].id] = v[i].w / cum;
}
static void row(float *x, int kind) {
    const float wide = (float[]){ 3.f, 6.f, 1.5f, 10.f }[kind % 4];
    for (int i = 0; i < V; i++) x[i] = -20 + wide * (unit() + unit() + unit() - 1.5f);
    for (int i = 0, n = 1 + draw() % 30; i < n; i++) x[draw() % V] = -unit() * 6;
    if (kind % 7 == 0) for (int i = 0; i < 40; i++) x[draw() % V] = -1.5f;     /* equals, on both sides of k */
    if (kind % 31 == 0) x[draw() % V] = -INFINITY;
}
/* test_m5_rule [part parts]: the parts do not depend on each other and can run at once. */
int main(int argc, char **argv) {
    const int part = argc > 2 ? atoi(argv[1]) : 0, parts = argc > 2 ? atoi(argv[2]) : 1;
    for (int i = 0; i < 20 + part; i++) state = state * 6364136223846793005ull + 1442695040888963407ull + part;
    static float x[V], w[DS4_M5_SAMPLE_CAP];
    static ds4_m5_candidates c;
    static double q[V], qd[V];
    static unsigned seen[V];
    const float P[] = { .95f, .9f, .5f, 1.f, .99f, .05f }, T[] = { 1.f, .7f, .2f, 1.5f }, M[] = { .05f, 0.f, .005f, .3f };
    const int K[] = { 0, 40, 1, 64, 200, 1000, 0, 5 };
    unsigned lists = 0, rows = 0;
    for (int t = 0; t < 60000 / parts; t++) {
        const m5_rule r = m5_make_rule(T[t % 4], K[draw() % 8], P[draw() % 6], M[draw() % 4]);
        if (r.plain) continue;
        assert(r.ok);
        row(x, t);
        list(x, &r, &c);
        shares(x, &r, q);
        const float u = unit();
        const int a = m5_draw_row(x, V, &r, u);
        assert(a >= 0 && q[a] > 0);
        rows++;
        if (!c.count || !m5_weights(&c, &r, false, w)) continue;
        lists++;
        double all = 0;
        unsigned n = 0, n0 = 0;
        for (uint32_t i = 0; i < c.count; i++) { all += w[i]; n += w[i] > 0; assert((w[i] > 0) == (q[c.ids[i]] > 0)); }
        for (int i = 0; i < V; i++) n0 += q[i] > 0;
        assert(n == n0);        /* the same words remain */
        for (uint32_t i = 0; i < c.count; i++) assert(fabs(w[i] / all - q[c.ids[i]]) < 1e-6);
        assert(m5_fall(c.ids, w, c.count, u) == a);
    }
    printf("M5 rule: %u rows, %u decided by the list, the same words and shares\n", rows, lists);
    assert(lists > rows * .5);     /* many of these rows are flatter than those of a model */

    /* The loop of the engine: draft and target draw with the same number, the target's word is written. */
    double worst = 0, same = 0, tries = 0;
    for (int t = part; t < 60; t += parts) {
        const m5_rule r = m5_make_rule(T[t % 4], K[t % 8], P[t % 3], M[t % 4]);
        static float y[V];
        static ds4_m5_candidates d;
        float wd[DS4_M5_SAMPLE_CAP];
        row(x, 4 * t + 1);
        for (int i = 0; i < V; i++) y[i] = x[i] + (unit() - .5f);
        list(x, &r, &c); list(y, &r, &d);
        shares(x, &r, q); shares(y, &r, qd);
        if (!c.count || !d.count || !m5_weights(&c, &r, false, w)) continue;
        assert(m5_weights(&d, &r, true, wd));
        memset(seen, 0, sizeof(seen));
        enum { N = 200000 };
        for (int i = 0; i < N; i++) {
            const float u = unit();
            const int guess = m5_fall(d.ids, wd, d.count, u), word = m5_fall(c.ids, w, c.count, u);
            seen[word]++;
            same += guess == word; tries++;
        }
        double chi = 0; int freedom = -1;
        for (int i = 0; i < V; i++) {
            if (q[i] <= 0) { assert(!seen[i]); continue; }
            if (q[i] * N < 5) continue;
            chi += (seen[i] - q[i] * N) * (seen[i] - q[i] * N) / (q[i] * N); freedom++;
        }
        if (freedom > 0) { const double z = (chi - freedom) / sqrt(2. * freedom); if (z > worst) worst = z; }
    }
    printf("M5 rule: worst chi2 %.1f sigma, draft kept %.0f %%\n", worst, 100 * same / tries);
    assert(worst < 5);
    return 0;
}
