// Where the text already holds its own last words: what followed them there is proposed again, a whole line at a time.
// Host only, a few microseconds.  Like any draft it changes the speed: each token is still the one that the model draws.
//
// Adapted from CopyIndex of Ember (src/glimmer/glimmer_worker.cu), as are the lengths asked for in glm_copy_kept.
//   Copyright (c) 2026 Kryzern, MIT License: licenses/ember-MIT.txt
// Written again in C; it also follows a text that goes back or changes, and a passage that runs into the end goes round.
#ifndef DS4_GLIMMER_COPY_H
#define DS4_GLIMMER_COPY_H
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { GLC_GROUP = 8, GLC_LOOKS = 64, GLC_STEPS = 512, GLC_MOST = 512, GLC_BITS = 18, GLC_LEAST = 16, GLC_LONG = 96 };
struct glm_copy {
    const int *text; int ctx;                    // the caller's tokens, and how many positions the caches hold
    int *tok, *prev, *last;                      // a copy of those known; the former end of a group with the same hash, and the last one
    int cap, done;                               // the groups that end before done are known
};

static inline uint32_t glc_mix(uint32_t h, int t) { h = (h ^ (uint32_t)t)*0x9E3779B1u; return h ^ h >> 15; }
static inline uint32_t glc_hash(const int *t, int next) {        // of t[0 .. GLC_GROUP - 1) and next
    uint32_t h = 0;
    for (int i = 0; i < GLC_GROUP - 1; i++) h = glc_mix(h, t[i]);
    return glc_mix(h, next) >> (32 - GLC_BITS);
}
static inline void glc_free(struct glm_copy *x) { free(x->tok); free(x->prev); free(x->last); x->tok = x->prev = x->last = NULL; x->cap = x->done = 0; }
// Makes text[0 .. n) known.  fresh: the text may be another one from any position on; otherwise it only went on.  0: no memory.
static inline int glc_know(struct glm_copy *x, int n, int fresh) {
    if (n > x->cap) {
        const int cap = n + n/2 + 4096;
        int *const a = (int *)realloc(x->tok, (size_t)cap*sizeof(int)); if (a) x->tok = a;
        int *const b = (int *)realloc(x->prev, (size_t)cap*sizeof(int)); if (b) x->prev = b;
        if (!x->last && (x->last = (int *)malloc(sizeof(int) << GLC_BITS))) for (int i = 0; i < 1 << GLC_BITS; i++) x->last[i] = -1;
        if (!a || !b || !x->last) return 0;
        x->cap = cap;
    }
    int same = x->done < n ? x->done : n;
    if (fresh) { int i = 0; while (i < same && x->tok[i] == x->text[i]) i++; same = i; }
    for (; x->done > same; x->done--) {          // the last ones known leave first: each gives its place back to the one before
        const int e = x->done - 1;
        if (e >= GLC_GROUP - 1) x->last[glc_hash(x->tok + e - (GLC_GROUP - 1), x->tok[e])] = x->prev[e];
    }
    for (int e = same; e < n; e++) {
        x->tok[e] = x->text[e]; x->prev[e] = -1;
        if (e < GLC_GROUP - 1) continue;
        int *const head = &x->last[glc_hash(x->tok + e - (GLC_GROUP - 1), x->tok[e])];
        x->prev[e] = *head; *head = e;
    }
    x->done = n;
    return 1;
}
// The longest passage, the most recent among equals, that ends like text[0 .. n) then next.  Its length, and where it goes on.
static inline int glc_find(const struct glm_copy *x, int n, int next, int *at) {
    const int *const s = x->tok; int best = 0;
    if (n < GLC_GROUP) return 0;
    int e = x->last[glc_hash(s + n - (GLC_GROUP - 1), next)];
    for (int look = 0, step = 0; e >= 0 && look < GLC_LOOKS && step < GLC_STEPS; step++, e = x->prev[e]) {
        if (s[e] != next) continue;
        int l = 1;
        while (l < GLC_MOST && l <= e && s[e - l] == s[n - l]) l++;
        if (l < GLC_GROUP) continue;             // another group with the same hash
        look++;
        if (l > best) { best = l; *at = e + 1; if (l == GLC_MOST) break; }
    }
    return best;
}
// The length to ask for after a line that gave `kept` tokens: a text that only looks like a copy soon stops paying for lines.
static inline int glm_copy_kept(int need, int kept) {
    if (kept >= 20) return GLC_LEAST;
    if (kept >= 14) return need;
    need = 2*(need > GLC_LEAST ? need : GLC_LEAST);
    return need < GLC_LONG ? need : GLC_LONG;
}
#endif
