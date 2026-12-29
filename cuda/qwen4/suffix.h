/* Proposals from the text itself: the last tokens are looked up in what was read and written before, and what followed
 * them there is proposed again.  Host only, a microsecond or so.  Like any draft it changes the speed, never the text. */
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { QS_LEAST = 4, QS_MOST = 32, QS_TRIES = 24, QS_BITS = 15, QS_BINS = 5, QS_STEP = 8, QS_CHECK = 16384 };
typedef struct {
    int *tok, *prev, *last;                  /* a copy of the tokens seen, the former end with the same hash, the last one */
    uint32_t cap, done;                      /* groups of QS_LEAST tokens that end before `done` are known */
    float hit[QS_BINS], seen[QS_BINS];       /* of this text: first proposals by length of the match */
} qwen4_suffix;

static inline void qs_free(qwen4_suffix *x) { free(x->tok); free(x->prev); free(x->last); memset(x, 0, sizeof(*x)); }
static inline uint32_t qs_hash(const int *t) {
    uint32_t h = 0;
    for (int i = 0; i < QS_LEAST; i++) h = (h ^ (uint32_t)t[i]) * 0x9E3779B1u, h ^= h >> 15;
    return h >> (32 - QS_BITS);
}
static inline int qs_bin(uint32_t match) { return match < 6 ? 0 : match < 9 ? 1 : match < 14 ? 2 : match < 24 ? 3 : 4; }
/* the chance that the first proposal is right, then each of the next ones */
static inline float qs_chance(const qwen4_suffix *x, uint32_t match) {
    static const float before[QS_BINS] = {0.45f, 0.60f, 0.72f, 0.82f, 0.90f};
    const int b = qs_bin(match);
    return (x->hit[b] + 6.0f * before[b]) / (x->seen[b] + 6.0f);
}
static inline void qs_note(qwen4_suffix *x, uint32_t match, bool right) {
    const int b = qs_bin(match);
    x->hit[b] = 0.95f * x->hit[b] + (right ? 1.0f : 0.0f);
    x->seen[b] = 0.95f * x->seen[b] + 1.0f;
}
/* The text went back to `pos` tokens, 0 when another one is about to come: what was known after them is read again. */
static inline void qs_back(qwen4_suffix *x, uint32_t pos) { if (x->done > pos) x->done = pos; }
/* The tokens said to follow text[0 .. n) and then `next`: `most` of them in out, the length of the match, 0 when none. */
static inline uint32_t qs_find(qwen4_suffix *x, const int *text, uint32_t n, int next, uint32_t most, int *out) {
    if (n < QS_LEAST || !most) return 0;
    if (n + 1u > x->cap) {
        const uint32_t cap = n + 1u + n / 2u + 4096u;
        int *const tok = (int *)realloc(x->tok, (size_t)cap * sizeof(int));
        if (tok) x->tok = tok;
        int *const prev = (int *)realloc(x->prev, (size_t)cap * sizeof(int));
        if (prev) x->prev = prev;
        if (!x->last) { x->last = (int *)malloc(sizeof(int) << QS_BITS); x->done = 0; }
        if (!tok || !prev || !x->last) return 0;
        x->cap = cap;
    }
    /* What is known must be the text up to there: all of it is compared, 2 us for 32768 tokens.  A longer one that goes on by a
     * block at a time is known by its last tokens: whoever goes back or takes another text says so (qs_back). */
    const bool goes_on = x->done < n && n - x->done <= QS_STEP;
    if (x->done > n) x->done = n;
    const uint32_t check = goes_on && x->done > QS_CHECK ? QS_CHECK : x->done;
    if (!x->done || memcmp(x->tok + x->done - check, text + x->done - check, check * sizeof(int))) {     /* another text */
        x->done = 0;
        for (uint32_t i = 0; i < 1u << QS_BITS; i++) x->last[i] = -1;
        memset(x->hit, 0, sizeof(x->hit)); memset(x->seen, 0, sizeof(x->seen));
    }
    for (uint32_t e = x->done; e < n; e++) {
        x->tok[e] = text[e];
        x->prev[e] = -1;
        if (e + 1u < QS_LEAST) continue;
        int *const head = &x->last[qs_hash(x->tok + e + 1u - QS_LEAST)];
        x->prev[e] = *head < (int)e ? *head : -1;
        *head = (int)e;
    }
    x->done = n;
    x->tok[n] = next;                                /* cap > n; written again by the next call */
    const int *const s = x->tok;
    uint32_t best = 0, from = 0;
    int e = x->last[qs_hash(s + n + 1u - QS_LEAST)];
    for (int i = 0; i < QS_TRIES && e >= 0; i++, e = x->prev[e]) {
        if (e >= (int)n) continue;                   /* left by a rewind */
        uint32_t l = 0;
        while (l < QS_MOST && l <= (uint32_t)e && s[(uint32_t)e - l] == s[n - l]) l++;
        if (l > best) { best = l; from = (uint32_t)e + 1u; if (l == QS_MOST) break; }
    }
    if (best < QS_LEAST) return 0;
    for (uint32_t i = 0; i < most; i++) out[i] = from + i <= n ? s[from + i] : out[from + i - n - 1u];       /* a loop goes on */
    return best;
}
