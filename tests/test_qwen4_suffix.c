/* The draft from the text itself, against a plain search. */
#include "../cuda/qwen4/suffix.h"
#include <stdio.h>
static int bad;
#define CHECK(c) do { if (!(c)) { printf("FAILED line %d: %s\n", __LINE__, #c); bad++; } } while (0)
static uint32_t plain(const int *s, uint32_t n) {      /* longest match of the end of s[0 .. n] before it */
    uint32_t best = 0;
    for (uint32_t e = 0; e < n; e++) { uint32_t l = 0; while (l < QS_MOST && l <= e && s[e - l] == s[n - l]) l++; if (l > best) best = l; }
    return best;
}
int main(void) {
    qwen4_suffix x; memset(&x, 0, sizeof(x));
    int out[8];
    const int a[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3};
    CHECK(qs_find(&x, a, 12, 4, 7, out) == 4);
    CHECK(out[0] == 5 && out[4] == 9 && out[5] == 1 && out[6] == 2);
    CHECK(qs_find(&x, a, 12, 5, 7, out) == 0);
    int loop[40]; for (int i = 0; i < 40; i++) loop[i] = i % 3;
    CHECK(qs_find(&x, loop, 39, 0, 7, out) >= 4);       /* another text; a loop goes on past its end */
    for (int i = 0; i < 7; i++) CHECK(out[i] == (40 + i) % 3);
    enum { N = 6000 }; static int s[N + 1]; uint32_t r = 7, found = 0, same = 0;
    for (int i = 0; i <= N; i++) { r = r * 1103515245u + 12345u; s[i] = i > 200 && (r >> 16) % 5 ? s[i - 150 - (int)((r >> 20) % 3 == 0)] : (int)((r >> 16) % 50); }
    for (uint32_t n = 100; n < N; n += 1 + n % 7) {
        const uint32_t l = qs_find(&x, s, n, s[n], 7, out), p = plain(s, n);
        CHECK(l <= p && (l == 0 || l >= QS_LEAST)); if (p >= QS_LEAST) { found++; same += l == p; }
        if (n % 97 == 0) { const uint32_t back = n - 60; (void)qs_find(&x, s, back, 49, 7, out); CHECK(x.done == back); }      /* a rewind */
    }
    CHECK(found > 100 && same * 10 >= found * 9);
    /* the same text with some words changed far from its end, asked again: nothing of the former one is proposed */
    enum { M = 400 }; static int u[M + 1]; for (int i = 0; i <= M; i++) u[i] = 1000 + i;
    const int key[] = {7, 8, 9, 10, 11, 12}; memcpy(u + 50, key, sizeof(key)); memcpy(u + M - 4, key, 5 * sizeof(int));
    CHECK(qs_find(&x, u, M, u[M], 7, out) == 5 && out[0] == 12);
    for (int i = 50; i < 56; i++) u[i] = 3000 + i;
    CHECK(qs_find(&x, u, M, u[M], 7, out) == 0);
    memcpy(u + 90, key, sizeof(key)); u[95] = 77;           /* and shorter than what was known */
    CHECK(qs_find(&x, u, M - 1, u[M - 1], 7, out) == 4 && out[0] == 11);
    /* another text a few tokens longer, with the 64 tokens before the former end at the same places: not taken for the same one */
    enum { A = 1000, B = 1004, C = 20000 }; static int v[C + 8], w[C + 8]; for (int i = 0; i < C + 8; i++) v[i] = w[i] = 5000 + i;
    memcpy(v + 300, key, sizeof(key)); memcpy(w + B - 4, key, 5 * sizeof(int));
    (void)qs_find(&x, v, A, v[A], 7, out);
    CHECK(qs_find(&x, w, B, w[B], 7, out) == 0);
    qs_back(&x, 0); (void)qs_find(&x, v, C, v[C], 7, out);          /* longer than what is compared each time: the caller says it */
    memcpy(w + B - 4, v + B - 4, 5 * sizeof(int)); memcpy(w + C, key, 5 * sizeof(int));
    qs_back(&x, 0); CHECK(qs_find(&x, w, C + 4, w[C + 4], 7, out) == 0);
    CHECK(qs_chance(&x, 4) > 0.4f); for (int i = 0; i < 50; i++) qs_note(&x, 4, false);
    CHECK(qs_chance(&x, 4) < 0.2f && qs_chance(&x, 40) > 0.85f);
    qs_free(&x);
    printf("draft from the text: %u matches, %u the longest, %s\n", found, same, bad ? "FAILED" : "ok");
    return bad != 0;
}
