#include "ds4.h"
#include "ds4_gpu.h"
#include "ds4_m5_sample.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t state = 1337;
static uint32_t draw(void) {
    state ^= state << 13;
    state ^= state >> 17;
    return state ^= state << 5;
}

int main(void) {
    enum { B = 128, V = 1031 };
    static float x[B][V];
    static ds4_m5_candidates compact[B];
    assert(ds4_gpu_init());
    ds4_gpu_tensor *input = ds4_gpu_tensor_alloc(sizeof x);
    ds4_gpu_tensor *tmp = ds4_gpu_tensor_alloc(DS4_M5_SAMPLE_BYTES(B, V));
    assert(input && tmp);
    unsigned packed = 0, fallback = 0;
    for (unsigned batch = 0; batch < 1024; batch++) {
        const float temp = (float[]){1.f, .2f, .75f, 1.8f}[batch % 4];
        const float min_p = (float[]){.005f, .01f, .5f, .8f}[batch / 4 % 4];
        double gap = m5_sample_gap(temp, 0, 1, min_p);
        assert(gap > 0);
        for (int r = 0; r < B; r++) {
            for (int i = 0; i < V; ++i) x[r][i] = -(draw() % 60000 * .001f);
            x[r][draw() % V] = 0;
            switch (r % 32) {
                case 0: memset(x[r], 0, sizeof x[r]); break;
                case 1: x[r][0] = NAN; break;
                case 2: x[r][V-1] = INFINITY; break;
                case 3: x[r][511] = -INFINITY; break;
                case 4: x[r][0] = x[r][V-1] = 1; break;
                case 5: for (int i = 0; i < V; i++) x[r][i] = i < 512 ? 0 : -100; break;
                default:
                    x[r][0] = 0;
                    x[r][1] = temp * logf(min_p);
                    x[r][2] = nextafterf(x[r][1], -FLT_MAX);
                    x[r][3] = nextafterf(x[r][1], FLT_MAX);
            }
        }
        assert(ds4_gpu_tensor_write(input, 0, x, sizeof x));
        assert(ds4_gpu_m5_candidates(tmp, input, V, B, gap));
        assert(ds4_gpu_tensor_read(tmp, 0, compact, sizeof compact));
        for (int r = 0; r < B; ++r) {
            ds4_m5_candidates *c = &compact[r];
            assert(c->count <= DS4_M5_SAMPLE_CAP);
            assert((c->count == 0) == (r % 32 < 4));
            for (unsigned j = 0; j < c->count; j++) {
                assert((unsigned)c->ids[j] < V && (!j || c->ids[j] > c->ids[j-1]));
                assert(!memcmp(&c->logits[j], &x[r][c->ids[j]], sizeof(float)));
            }
            uint64_t a = draw(), b = a;
            int ref = ds4_sample_logits(x[r], V, temp, 0, 1, min_p, &a);
            int got;
            if (c->count) {
                packed++;
                got = c->ids[ds4_sample_logits(c->logits, c->count, temp, 0, 1, min_p, &b)];
            } else {
                float row[V];
                fallback++;
                assert(ds4_gpu_tensor_read(input, r * sizeof row, row, sizeof row));
                got = ds4_sample_logits(row, V, temp, 0, 1, min_p, &b);
            }
            assert(ref == got && a == b);
        }
    }
    printf("M5 CUDA sample: %u packed, %u full rows, IDs and RNG identical\n", packed, fallback);
    /* top_k and top_p: a list that says it is enough draws the word of the whole row, at every share */
    packed = fallback = 0;
    unsigned uneasy = 0;
    for (unsigned batch = 0; batch < 768; batch++) {
        const float temp = (float[]){1.f, .2f, .75f, 1.8f}[batch % 4], p = (float[]){.95f, 1.f, .5f, .99f, .8f, .1f}[batch / 4 % 6];
        const float min_p = (float[]){0, .005f, .05f}[batch / 24 % 3];
        const int k = (int[]){0, 1, 20, 40, 128, 129, 600, 1024}[batch / 72 % 8];
        const m5_rule rule = m5_make_rule(temp, k, p, min_p);
        if (rule.plain) continue;
        assert(rule.ok);
        for (int r = 0; r < B; r++) {
            const float slope = (float[]){.02f, .1f, 2.f, 9.f}[r / 8 % 4];     /* from a flat row to a sharp one */
            for (int i = 0; i < V; ++i) x[r][i] = -(draw() % 60000 * .001f) * slope;
            switch (r % 8) {
                case 0: for (int i = 0; i < V; i++) x[r][i] = floorf(x[r][i]); break;                 /* many equals */
                case 1: x[r][draw() % V] = r % 3 ? NAN : INFINITY; break;
                case 2: x[r][draw() % V] = 12; break;
                case 3: for (int i = 0; i < 30; i++) x[r][draw() % V] = 5 - .1f * i; break;
            }
        }
        assert(ds4_gpu_tensor_write(input, 0, x, sizeof x));
        assert(ds4_gpu_m5_nucleus(tmp, input, V, B, rule.gap, temp, rule.k, rule.p));
        assert(ds4_gpu_tensor_read(tmp, 0, compact, sizeof compact));
        for (int r = 0; r < B; ++r) {
            ds4_m5_candidates *c = &compact[r];
            float w[DS4_M5_SAMPLE_CAP];
            assert(c->count <= DS4_M5_SAMPLE_CAP);
            if (r % 8 == 1) assert(!c->count);
            for (unsigned j = 0; j < c->count; j++) {
                assert((unsigned)c->ids[j] < V && (!j || c->ids[j] > c->ids[j-1]));
                assert(!memcmp(&c->logits[j], &x[r][c->ids[j]], sizeof(float)));
            }
            if (!m5_weights(c, &rule, false, w)) { c->count ? uneasy++ : fallback++; continue; }
            packed++;
            for (int i = 0; i < 8; i++) {
                const float u = (draw() >> 8) / 16777216.f;
                assert(m5_fall(c->ids, w, c->count, u) == m5_draw_row(x[r], V, &rule, u));
            }
        }
    }
    printf("M5 CUDA nucleus: %u lists draw the word of the whole row, %u too long or not finite, %u too close to call\n", packed, fallback, uneasy);
    assert(packed > 8 * uneasy);
    /* probability of the most likely token, against the CPU */
    enum { W = 98304 + 37 };
    static float y[W];
    ds4_gpu_tensor *big = ds4_gpu_tensor_alloc((W + 2 * ((W + 255) / 256)) * sizeof(float));
    ds4_gpu_tensor *prob = ds4_gpu_tensor_alloc(2 * sizeof(float));
    assert(big && prob);
    for (int t = 0; t < 200; t++) {
        const unsigned v = t & 1 ? W : 1 + draw() % W;
        float top = -FLT_MAX, got[2];
        double sum = 0;
        for (unsigned i = 0; i < v; i++) y[i] = (draw() % 40000) * .001f - 20;
        if (t % 4 < 2) y[draw() % v] = 20 + t * .1f;
        for (unsigned i = 0; i < v; i++) top = fmaxf(top, y[i]);
        for (unsigned i = 0; i < v; i++) sum += exp((double)y[i] - top);
        assert(ds4_gpu_tensor_write(big, 0, y, v * sizeof(float)));
        assert(ds4_gpu_m5_top_prob(prob, 1, big, v));
        assert(ds4_gpu_tensor_read(prob, 0, got, sizeof got));
        assert(fabs(got[1] - 1 / sum) < 1e-4);
    }
    puts("M5 CUDA top probability: 200 rows match the CPU");
    /* The word made from a draft follows the target's shares: chi2 of 400000 words, 40 pairs of lists. */
    enum { WORDS = 60, N = 400000 };
    unsigned kept = 0;
    double worst = 0, most = 0;
    for (int t = 0; t < 40; t++) {
        ds4_m5_candidates c = { 0 }, dc = { 0 };
        float p[DS4_M5_SAMPLE_CAP], q[DS4_M5_SAMPLE_CAP], of[WORDS] = { 0 }, dr[WORDS] = { 0 };
        static unsigned seen[WORDS];
        memset(seen, 0, sizeof seen);
        const float temp = t % 3 ? 1.f : .6f;
        for (int i = 0; i < WORDS; i++) {
            const float base = -(draw() % 6000 * .001f);
            if (draw() % 5) { c.ids[c.count] = i; c.logits[c.count++] = base; }
            if (draw() % 5) { dc.ids[dc.count] = i; dc.logits[dc.count++] = base * .5f - (draw() % 3000 * .001f); }
        }
        m5_shares(&c, temp, .005f, p);
        m5_shares(&dc, temp, .005f, q);
        for (unsigned i = 0; i < c.count; i++) of[c.ids[i]] = p[i];
        for (unsigned i = 0; i < dc.count; i++) dr[dc.ids[i]] = q[i];
        double same = 0, chi = 0;
        int free_n = -1;
        for (int i = 0; i < WORDS; i++) same += fminf(of[i], dr[i]);
        unsigned k0 = kept;
        for (int i = 0; i < N; i++) {
            const float u = (draw() >> 8) / 16777216.f, v = (draw() >> 8) / 16777216.f, w = (draw() >> 8) / 16777216.f;
            const int d = dc.ids[m5_draw(q, dc.count, w)], x = m5_exact_word(&c, &dc, q, d, temp, .005f, u, v);
            seen[x]++;
            kept += x == d;
        }
        for (int i = 0; i < WORDS; i++) {
            if (of[i] <= 0) { assert(!seen[i]); continue; }
            const double e = (double)of[i] * N;
            chi += (seen[i] - e) * (seen[i] - e) / e;
            free_n++;
        }
        const double z = (chi - free_n) / sqrt(2. * free_n);
        if (z > worst) worst = z;
        const double off = fabs((kept - k0) / (double)N - same);
        if (off > most) most = off;
    }
    printf("M5 exact draft: worst of 40 chi2 %.1f sigma, share kept within %.4f of the most possible\n", worst, most);
    assert(worst < 5 && most < .004);
    ds4_gpu_tensor_free(big);
    ds4_gpu_tensor_free(prob);
    ds4_gpu_tensor_free(input);
    ds4_gpu_tensor_free(tmp);
    ds4_gpu_cleanup();
}
