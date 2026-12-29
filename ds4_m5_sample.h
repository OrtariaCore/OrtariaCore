#pragma once
#include <stdint.h>

/* Candidates in the order of the vocabulary. A zero count requests a full-row read. */
#define DS4_M5_SAMPLE_CAP 512
typedef struct {
    uint32_t count;
    /* ds4_gpu_m5_nucleus only.  whole: no word left out could be drawn, except by top_p.  mass: bounds of the sum of
     * exp((logit - best)/T) over the top_k best words, or over all of them; what top_p is a share of. */
    uint32_t whole;
    float mass[2];
    int32_t ids[DS4_M5_SAMPLE_CAP];
    float logits[DS4_M5_SAMPLE_CAP];
} ds4_m5_candidates;

int ds4_gpu_m5_top_prob(ds4_gpu_tensor *out, uint32_t out_index,
                        ds4_gpu_tensor *logits, uint32_t vocab);
int ds4_gpu_m5_candidates(ds4_gpu_tensor *scratch, const ds4_gpu_tensor *logits,
                          uint32_t vocab, uint32_t rows, double gap);
/* The same list with top_k and top_p: the words that can be drawn, a few more, and the mass top_p is counted on.
 * gap: m5_sample_gap of min_p alone, or 0 without min_p. */
int ds4_gpu_m5_nucleus(ds4_gpu_tensor *scratch, const ds4_gpu_tensor *logits,
                       uint32_t vocab, uint32_t rows, double gap, float temp, int top_k, float top_p);
/* Room for either list: the lists, two words for each 256 logits, and a histogram for each row. */
#define DS4_M5_NUCLEUS_BINS 256
#define DS4_M5_SAMPLE_BYTES(rows, vocab) ((uint64_t)(rows) * (sizeof(ds4_m5_candidates) + 2u * (((vocab) + 255u) / 256u) * sizeof(float) + \
                                                              DS4_M5_NUCLEUS_BINS * 12u + 16u))

#if !defined(__CUDACC__) && !defined(__HIP__)
#include <math.h>
#include <float.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
// Bound the gap using the CPU sampler's own rejection test. Allow much
// more than two float roundings (subtract/divide) and CUDA subnormal FTZ.
// If expf cannot certify a cutoff, keep the full CPU path.
static inline double m5_sample_gap(float temp, int k, float p, float min_p) {
    if (!(temp >= FLT_MIN && isfinite(temp) && k <= 0 && p >= 1 && isfinite(p) &&
          min_p >= FLT_MIN && min_p <= 1)) return 0;
    float cutoff = logf(min_p);
    for (int i = 0; i < 8; ++i) {
        cutoff = nextafterf(cutoff, -FLT_MAX);
        if (expf(cutoff) < min_p)
            return (0.001 - (double)cutoff) * temp * 1.00001 + 1.e-30;
    }
    return 0;
}

/* How a word is drawn.  Plain: min_p only, as ever.  With top_k or top_p the words that remain are the same as those of
 * sample_top_p_min_p (the top_k best; from the best down, until one is below min_p or their share of the mass reaches
 * top_p), but the number drawn runs through them in the order of the vocabulary, as in the plain rule, and not from the
 * best down: the draft and the target then fall on the same word much more often, and the chances are the same. */
typedef struct {
    float temp, p, min_p;
    int k;              /* 0: all */
    double gap;         /* of min_p; 0: no bound */
    bool plain, ok;     /* ok: a list from the card can do */
} m5_rule;
static inline m5_rule m5_make_rule(float temp, int k, float p, float min_p) {
    m5_rule r = { .temp = temp, .p = p <= 0.0f || p > 1.0f ? 1.0f : p, .min_p = min_p > 0.0f ? min_p : 0.0f, .k = k <= 0 ? 0 : k > 1024 ? 1024 : k };
    r.plain = !r.k && r.p >= 1.0f;
    r.gap = m5_sample_gap(temp, 0, 1.0f, r.min_p);
    r.ok = r.plain ? r.gap > 0 : temp >= FLT_MIN && isfinite(temp) && isfinite(r.p) && r.min_p <= 1.0f;
    return r;
}
static inline bool m5_same_rule(const m5_rule *a, const m5_rule *b) {
    return a->temp == b->temp && a->p == b->p && a->min_p == b->min_p && a->k == b->k;
}
typedef struct { float logit, w; int id; uint32_t at; } m5_word;
static inline int m5_word_order(const void *a, const void *b) {   /* best first; the first of the vocabulary among equals */
    const m5_word *x = a, *y = b;
    return x->logit > y->logit ? -1 : x->logit < y->logit ? 1 : (x->id > y->id) - (x->id < y->id);
}
/* Rounding of the sums, on the card and here: closer to top_p than this, the row is read whole. */
#define M5_MASS_EPS 2.e-5
/* How many of the n words, best first, remain; -1: not certain.  whole: no other word can be above min_p. */
static inline int m5_cut(const m5_word *v, int n, const m5_rule *r, double lo, double hi, bool whole) {
    double sum = 0;
    if (r->k && n >= r->k) { n = r->k; whole = true; }
    if (r->k && n == r->k) { lo = 0; for (int i = 0; i < n; i++) lo += v[i].w; hi = lo; }
    for (int i = 0; i < n; i++) {
        if (i && v[i].w < r->min_p) return i;
        sum += v[i].w;
        if (r->p >= 1.0f) continue;
        if (sum >= (double)r->p * hi * (1 + M5_MASS_EPS)) return i + 1;
        if (sum > (double)r->p * lo * (1 - M5_MASS_EPS)) return -1;
    }
    return whole ? n : -1;
}
/* w[i]: weight of each candidate, 0 when it cannot be drawn.  False: not certain (`near`: then the nearest guess). */
static inline bool m5_weights(const ds4_m5_candidates *c, const m5_rule *r, bool near, float *w) {
    m5_word v[DS4_M5_SAMPLE_CAP];
    float top = -FLT_MAX;
    if (!c->count || c->count > DS4_M5_SAMPLE_CAP) return false;
    for (uint32_t i = 0; i < c->count; i++) if (c->logits[i] > top) top = c->logits[i];
    for (uint32_t i = 0; i < c->count; i++) v[i] = (m5_word){ c->logits[i], expf((c->logits[i] - top) / r->temp), c->ids[i], i };
    qsort(v, c->count, sizeof(v[0]), m5_word_order);
    int n = m5_cut(v, (int)c->count, r, c->mass[0], c->mass[1], c->whole != 0);
    if (n < 0 && !near) return false;
    if (n < 0) {
        m5_rule sure = *r;
        sure.p = r->p * (1 - 3 * (float)M5_MASS_EPS);
        const double mid = .5 * ((double)c->mass[0] + c->mass[1]);
        n = m5_cut(v, (int)c->count, &sure, mid, mid, true);
        if (n < 0) n = (int)c->count;
    }
    memset(w, 0, c->count * sizeof(*w));
    for (int i = 0; i < n; i++) w[v[i].at] = v[i].w;
    return true;
}
/* The word where the share u falls. */
static inline int m5_fall(const int32_t *ids, const float *w, uint32_t n, float u) {
    float sum = 0.0f;
    int last = -1;
    for (uint32_t i = 0; i < n; i++) sum += w[i];
    float left = u * sum;
    for (uint32_t i = 0; i < n; i++) {
        if (w[i] <= 0.0f) continue;
        last = ids[i];
        left -= w[i];
        if (left <= 0.0f) break;
    }
    return last;
}
/* The same draw from a whole row, for the rows the list cannot decide. */
static inline int m5_id_order(const void *a, const void *b) { return ((const m5_word *)a)->id - ((const m5_word *)b)->id; }
static inline int m5_draw_row(const float *logits, uint32_t vocab, const m5_rule *r, float u) {
    float top = -INFINITY;
    uint32_t n = 0;
    double mass = 0;
    for (uint32_t i = 0; i < vocab; i++) if (isfinite(logits[i]) && logits[i] > top) top = logits[i];
    if (!isfinite(top)) return -1;
    m5_word *v = malloc(vocab * sizeof(*v));
    if (!v) return -1;
    for (uint32_t i = 0; i < vocab; i++) {
        if (!isfinite(logits[i])) continue;
        const float w = expf((logits[i] - top) / r->temp);
        mass += w;
        if (w < r->min_p && !(r->k && r->p < 1.0f)) continue;
        v[n++] = (m5_word){ logits[i], w, (int)i, 0 };
    }
    /* few words remain in nearly every row: the best 1024 first, all of them when these do not close the list */
    int kept = -1;
    if (n > 4096) {
        m5_word *h = malloc(1024 * sizeof(*h));
        uint32_t m = 0;
        for (uint32_t i = 0; h && i < n; i++) {     /* h[0]: the worst one kept */
            uint32_t at;
            if (m < 1024) {
                for (at = m++; at && m5_word_order(&h[(at - 1) / 2], &v[i]) < 0; at = (at - 1) / 2) h[at] = h[(at - 1) / 2];
            } else {
                if (m5_word_order(&v[i], &h[0]) > 0) continue;
                for (at = 0;;) {
                    uint32_t c = 2 * at + 1;
                    if (c >= m) break;
                    if (c + 1 < m && m5_word_order(&h[c + 1], &h[c]) > 0) c++;
                    if (m5_word_order(&h[c], &v[i]) <= 0) break;
                    h[at] = h[c];
                    at = c;
                }
            }
            h[at] = v[i];
        }
        if (h) {
            qsort(h, m, sizeof(*h), m5_word_order);
            kept = m5_cut(h, (int)m, r, mass, mass, false);
            if (kept > 0) memcpy(v, h, (size_t)kept * sizeof(*v));
        }
        free(h);
    }
    if (kept < 0) {
        qsort(v, n, sizeof(*v), m5_word_order);
        double sum = 0, all = mass;
        if (r->k && n > (uint32_t)r->k) n = (uint32_t)r->k;
        if (r->k) { all = 0; for (uint32_t i = 0; i < n; i++) all += v[i].w; }
        for (kept = 0; kept < (int)n; ) {
            if (kept && v[kept].w < r->min_p) break;
            sum += v[kept++].w;
            if (r->p < 1.0f && sum >= (double)r->p * all) break;
        }
    }
    qsort(v, (size_t)kept, sizeof(*v), m5_id_order);
    float sum = 0.0f;
    for (int i = 0; i < kept; i++) sum += v[i].w;
    float left = u * sum;
    int word = -1;
    for (int i = 0; i < kept; i++) { word = v[i].id; left -= v[i].w; if (left <= 0.0f) break; }
    free(v);
    return word;
}

/* The shares the CPU sampler draws from, for top_k <= 0 and top_p >= 1. */
static inline void m5_shares(const ds4_m5_candidates *c, float temperature, float min_p, float *p) {
    float top = -FLT_MAX, sum = 0.0f;
    for (uint32_t i = 0; i < c->count; i++) if (c->logits[i] > top) top = c->logits[i];
    for (uint32_t i = 0; i < c->count; i++) {
        p[i] = expf((c->logits[i] - top) / temperature);
        if (p[i] < min_p) p[i] = 0.0f;
        sum += p[i];
    }
    for (uint32_t i = 0; i < c->count; i++) p[i] /= sum;
}
static inline uint32_t m5_draw(const float *p, uint32_t n, float u) {
    float low = 0.0f;
    uint32_t at = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (p[i] <= 0.0f) continue;
        at = i;
        low += p[i];
        if (u < low) break;
    }
    return at;
}
/* A word that follows the shares p of `c`, given `draft`, drawn from the shares q of `dc`; u and v: two numbers not used yet.
 * The draft is kept with probability p/q; or else the word comes from what p has more than q (Leviathan, Chen). */
static inline int m5_exact_word(const ds4_m5_candidates *c, const ds4_m5_candidates *dc, const float *q, int draft,
                                float temperature, float min_p, float u, float v) {
    float p[DS4_M5_SAMPLE_CAP], pd = 0.0f, qd = 0.0f, sum = 0.0f;
    m5_shares(c, temperature, min_p, p);
    for (uint32_t i = 0; i < c->count; i++) if (c->ids[i] == draft) pd = p[i];
    for (uint32_t i = 0; i < dc->count; i++) if (dc->ids[i] == draft) qd = q[i];
    if (u * qd < pd) return draft;
    for (uint32_t i = 0; i < c->count; i++) {
        for (uint32_t j = 0; j < dc->count && p[i] > 0.0f; j++)
            if (dc->ids[j] == c->ids[i]) { p[i] = p[i] > q[j] ? p[i] - q[j] : 0.0f; break; }
        sum += p[i];
    }
    if (sum <= 0.0f) return draft;  /* p = q but for the rounding */
    return c->ids[m5_draw(p, c->count, v * sum)];
}
#endif
