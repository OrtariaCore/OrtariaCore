// What needs the card: MODEL DRAFT [ENCODER], and the names of the tests in TESTS (all by default).
//   rings   the draft never holds positions of another conversation
//   memory  nothing more is taken once the engine is open; too little room, or unknown, is said by then
//   room    the memory told before the reading, with and without draft and images; the context chosen for what is free
//   setup   a kernel that the card refuses is named
//   lines   a pass of GLM_LINE rows gives the logits of one of GLM_ROWS, bit for bit, and what moves them: another cut, another place
//   fit     memory taken by others once the engine is open: a shorter context, or a refusal with the figures
//   print   the fingerprint of the weights does not depend on what else the card does
#include "../ds4_glimmer.h"
#include <cuda_runtime_api.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static int bad;
#define CHECK(c, ...) do { const bool c_ = (c); bad += !c_; printf(c_ ? "ok   " : "FAIL "); printf(__VA_ARGS__); puts(""); } while (0)
#ifndef CTX
#define CTX 262144                                             // -DCTX=65536 for the file of the 12 GB cards
#endif
static int doc[2][CTX];
static bool want(const char *t) { const char *l = getenv("TESTS"); return !l || strstr(l, t); }
static void reads(glm_engine *e, int d, int from, int to) {
    for (int p = from; p < to; p += 8192) if (glm_prefill(e, doc[d] + p, to - p < 8192 ? to - p : 8192, p)) { puts("FAIL reading"); exit(1); }
}

static void rings(glm_engine *e) {
    const int n = 16384; const size_t cell = glm_state_bytes(e, 1); uint8_t *had[2]; glm_lattice lat[2][GLM_BLOCK];
    glm_io *io = glm_io_open(e);
    for (int t = 0; t < 2; t++) {                               // the document on a new engine, then after another one
        if (t) reads(e, 1, 0, 20000);
        reads(e, 0, 0, n); had[t] = malloc(GLM_RING*cell);
        for (int p = 0; p < GLM_RING; p += GLM_RING_PART) {
            if (glm_state_get(io, 1, n - GLM_RING + p, n - GLM_RING + p + GLM_RING_PART)) exit(1);
            memcpy(had[t] + (size_t)p*cell, glm_io_buf(io), GLM_RING_PART*cell);
        }
        reads(e, 0, n - 1024, n - 1000);                        // back to an earlier point
        if (glm_draft(e, doc[0][n - 1000], n - 1000, NULL, 0)) exit(1);
        memcpy(lat[t], glm_lattices(e), sizeof lat[t]);
    }
    int stale = 0;                                              // a part is laid out layer by layer
    for (int p = 0; p < GLM_RING; p += GLM_RING_PART) stale += memcmp(had[0] + (size_t)p*cell, had[1] + (size_t)p*cell, GLM_RING_PART*cell) != 0;
    CHECK(!stale, "rings of the last %d positions, after another document: %d parts of %d hold something else", GLM_RING, stale, GLM_RING/GLM_RING_PART);
    CHECK(!memcmp(lat[0], lat[1], sizeof lat[0]), "guesses of the draft once back at n - 1024, after another document");
    glm_io_close(io); free(had[0]); free(had[1]);
}
static void CUDART_CB late(void *p) { (void)p; usleep(300000); }
static void print(glm_engine *e) {
    uint64_t a[4], b[4];
    if (glm_fingerprint(e, a)) exit(1);
    int same = 0;
    for (int i = 0; i < 3; i++) { cudaLaunchHostFunc(NULL, late, NULL); if (!glm_fingerprint(e, b)) same += !memcmp(a, b, sizeof a); }
    CHECK(same == 3 && a[0], "fingerprint while the default stream is busy: %d of 3 the same, %016llx then %016llx", same, (unsigned long long)a[0], (unsigned long long)b[0]);
}
static int broken;
cudaError_t __real_cudaMemGetInfo(size_t *, size_t *);
cudaError_t __wrap_cudaMemGetInfo(size_t *left, size_t *all) { return broken ? cudaErrorUnknown : __real_cudaMemGetInfo(left, all); }
static int refuse = -1;                                        // kernels that the card still takes, -1: all
cudaError_t __real_cudaFuncSetAttribute(const void *, enum cudaFuncAttribute, int);
cudaError_t __wrap_cudaFuncSetAttribute(const void *f, enum cudaFuncAttribute a, int v) { return refuse == 0 ? cudaErrorInvalidValue : (refuse -= refuse > 0, __real_cudaFuncSetAttribute(f, a, v)); }
static void setup(char **v) {
    const struct { int n; const char *name; } k[] = {{0, "gl_long_attn"}, {3, "gl_share<GL_TCG, false>"}, {17, "gl_read<false, true>"}};
    for (int i = 0; i < 3; i++) {
        char err[256] = "", want[64]; snprintf(want, sizeof want, "cannot run the kernel %s (", k[i].name);
        refuse = k[i].n; glm_engine *e = glm_open(v[1], v[2], CTX, err, sizeof err); refuse = -1;
        CHECK(!e && strstr(err, want) && strstr(err, "bytes of shared memory"), "a kernel that the card refuses: %s", e ? "opened" : err); glm_close(e);
    }
}
static size_t left(void) { size_t a = 0, b; __real_cudaMemGetInfo(&a, &b); return a; }
static int works(glm_engine *e, int pos, bool image) {         // a chunk, an image, replies of every size
    int depth[GLM_ROWS], acc[1] = {0}; uint32_t anc[GLM_ROWS]; for (int i = 0; i < GLM_ROWS; i++) { depth[i] = i; anc[i] = (2u << i) - 1; }
    if (glm_prefill(e, doc[0], 8192 - 100, pos)) return -1;
    if (image) {
        static uint8_t px[1024*28*28*3]; const int s[3][2] = {{32, 32}, {1, 1}, {1000, 1}};
        for (int i = 0; i < 3; i++) if (glm_encode(e, px, s[i][0], s[i][1]) || glm_prefill_image(e, pos)) return -1;
    }
    for (int n = 8; n <= GLM_ROWS; n += 8) for (int k = 0; k < 3; k++) if (glm_draft(e, 5, pos + 8000 + k, acc, k > 0) || glm_pass(e, doc[1], depth, anc, n, pos + 8000 + k, acc, k > 0)) return -1;
    return glm_prefill(e, doc[0], 300, pos + 8092) || glm_prefill(e, doc[0], 7, pos + 8092) ? -1 : 0;
}
static glm_engine *opens(char **v, int c, char *err) {
    glm_engine *e = glm_open(v[1], v[2], CTX, err, 256);
    if (e && c > 3 && glm_open_vision(e, v[3], err, 256)) { glm_close(e); return NULL; }
    return e;
}
static void memory(int c, char **v) {
    char err[256] = ""; size_t first = 0, used = 0;
    for (int t = 0; t < 2; t++) {
        const size_t before = left(); glm_engine *e = opens(v, c, err); if (!e) { CHECK(false, "%s", err); return; }
        const size_t open = left(); used = before - open; if (!t) first = used;
        const int at[] = {0, CTX/5*2, CTX - 12144};
        for (int i = 0; i < 3 && !t; i++) { const int r = works(e, at[i], c > 3); CHECK(!r && left() >= open, "at %d tokens: %ld KiB more than at the start", at[i], ((long)open - (long)left())/1024); }
        glm_close(e);
    }
    printf("     %zu MiB for the first engine\n", first >> 20);
    broken = 1; glm_engine *e = opens(v, c, err); broken = 0; CHECK(!e, "the free memory cannot be read: %s", e ? "opened" : err); glm_close(e);
    void *b = NULL;
    if (cudaMalloc(&b, left() - (1000 << 20)) != cudaSuccess) { CHECK(false, "ballast"); return; }
    e = opens(v, c, err); int need = 0, is = 0; const char *at = strstr(err, "memory: ");
    CHECK(!e && at && sscanf(at, "memory: %d MiB needed, %d free of", &need, &is) == 2 && need < (int)(first >> 20) + 64 && is <= 1000, "1000 MiB free, said before the reading: %s", e ? "opened" : err);
    glm_close(e); cudaFree(b); b = NULL;
    const size_t room = left() - used - (8 << 20);
    if (cudaMalloc(&b, room) != cudaSuccess) { CHECK(false, "ballast"); return; }
    e = opens(v, c, err); int r = 0; if (e) r = works(e, 0, c > 3);
    CHECK(!e && strstr(err, "GPU memory"), "8 MiB less than needed: %s%s", e ? "opened, and then the first text " : err, e ? r ? "failed" : "was read" : "");
    glm_close(e); cudaFree(b);
}
static void *ballast(size_t keep) {                            // leaves keep bytes free
    void *b = NULL; const size_t l = left(); if (l <= keep || cudaMalloc(&b, l - keep) != cudaSuccess) { CHECK(false, "ballast"); exit(1); } return b;
}
static void room(int c, char **v) {
    const size_t MIB = 1 << 20, margin = 256*MIB; char err[256] = ""; size_t need = 0, is = 0;
    for (int t = 0; t < 4; t++) {
        const char *d = t & 1 ? NULL : v[2], *i = t & 2 ? NULL : c > 3 ? v[3] : NULL; if (c < 4 && t < 2) continue;
        const int r = glm_room(v[1], d, i, CTX, 0, 0, &need, &is, err, sizeof err); if (r != CTX) { CHECK(false, "%s", err); return; }
        glm_engine *e = glm_open(v[1], d, CTX, err, sizeof err); if (!e || (i && glm_open_vision(e, i, err, sizeof err))) { CHECK(false, "%s", err); return; }
        const long over = (long)(need - (is - left()))/(long)MIB; glm_close(e);
        CHECK(over >= 16 && over < 48, "%s, %s: %zu MiB told, %ld more than taken (16 kept free)", d ? "draft" : "no draft", i ? "images" : "no images", need/MIB, over);
    }
    const char *i = c > 3 ? v[3] : NULL; int good = 0, down = 0, sizes = 0; const size_t all = left();
    for (int x = GLM_ROOM_MAX; x >= GLM_ROOM_MIN; x /= 2) {
        const int fits = glm_room(v[1], v[2], i, x, 0, 0, &need, &is, err, sizeof err) == x; const size_t n = need;
        if (!fits || n + margin + 4*MIB > all) continue;
        sizes++;
        void *b = ballast(n + margin + 2*MIB); good += glm_room(v[1], v[2], i, 0, 0, margin, &need, &is, err, sizeof err) == x && need == n; cudaFree(b);
        b = ballast(n + margin - 4*MIB); const int r = glm_room(v[1], v[2], i, 0, 0, margin, &need, &is, err, sizeof err); cudaFree(b);
        down += r == (x > GLM_ROOM_MIN ? x/2 : -1);
    }
    CHECK(sizes && good == sizes && down == sizes, "context for the free memory: %d of %d with room for it, %d of %d just short of it", good, sizes, down, sizes);
    CHECK(strstr(err, "32768 tokens") && strstr(err, "MiB needed and 256 of margin"), "too little for the smallest: %s", err);
}
// Rows of two passes: how many logits are not the same bits, the largest difference, and how many rows have another best token.
static void differ(const float *a, const float *b, int rows, const char *what, bool must) {
    long n = 0; int top = 0; double most = 0;
    for (int r = 0; r < rows; r++) {
        int x = 0, y = 0; const float *p = a + (size_t)r*GLM_VOCAB, *q = b + (size_t)r*GLM_VOCAB;
        for (int i = 0; i < GLM_VOCAB; i++) { n += memcmp(p + i, q + i, 4) != 0; const double d = p[i] > q[i] ? p[i] - q[i] : q[i] - p[i]; if (d > most) most = d; if (p[i] > p[x]) x = i; if (q[i] > q[y]) y = i; }
        top += x != y;
    }
    if (must) CHECK(!n, "%s: %ld logits of %ld differ, by %.4g at most", what, n, (long)rows*GLM_VOCAB, most);
    else printf("     %s: %ld logits of %ld differ, by %.4g at most, %d rows of %d have another best token\n", what, n, (long)rows*GLM_VOCAB, most, top, rows);
}
static void rows_of(glm_engine *e, float *out, int n) { for (int r = 0; r < n; r++) if (glm_logits(e, r, out + (size_t)r*GLM_VOCAB)) exit(1); }
static void lines(char **v) {
    char err[256] = ""; if (!glm_setup(1, 0)) { puts("     no lines on this card"); return; }
    glm_engine *e = glm_open(v[1], v[2], CTX, err, sizeof err); glm_setup(0, 0); if (!e) { CHECK(false, "%s", err); return; }
    float *a = malloc(sizeof(float)*GLM_LINE*GLM_VOCAB), *b = malloc(sizeof(float)*GLM_LINE*GLM_VOCAB);
    int depth[GLM_LINE], acc[GLM_LINE]; uint32_t anc[GLM_LINE]; for (int i = 0; i < GLM_LINE; i++) { depth[i] = acc[i] = i; anc[i] = (2u << i) - 1; }
    for (int t = 0; t < 2; t++) {
        const int p = t ? GLM_FAR + 1000 : 2000; char what[96];
        #define WHAT(s) (snprintf(what, sizeof what, "at %d, %s", p, s), what)
        reads(e, 0, 0, p);
        if (glm_pass(e, doc[0] + p, depth, anc, GLM_ROWS, p, NULL, 0)) exit(1);
        rows_of(e, a, GLM_ROWS);
        if (glm_pass(e, doc[0] + p, depth, anc, GLM_ROWS, p, NULL, 0)) exit(1);
        rows_of(e, b, GLM_ROWS); differ(a, b, GLM_ROWS, WHAT("the same pass twice"), true);
        if (glm_pass(e, doc[0] + p, depth, anc, GLM_LINE, p, NULL, 0)) exit(1);
        rows_of(e, b, GLM_ROWS); differ(a, b, GLM_ROWS, WHAT("a line of 24 rows and one of 32"), true);
        int tok[GLM_ROWS], d[GLM_ROWS]; uint32_t an[GLM_ROWS];            // the same words, one row further: another guess sits in row 1
        for (int i = 0; i < GLM_ROWS; i++) { const int j = i > 1 ? i - 1 : i; tok[i] = i == 1 ? doc[1][0] : doc[0][p + j]; d[i] = j; an[i] = i == 1 ? 3u : i ? (((2u << i) - 1) & ~2u) : 1u; }
        if (glm_pass(e, tok, d, an, GLM_ROWS, p, NULL, 0)) exit(1);
        rows_of(e, b, GLM_ROWS); differ(a, b, 1, WHAT("row 0 of a tree"), false); differ(a + GLM_VOCAB, b + 2*(size_t)GLM_VOCAB, GLM_ROWS - 2, WHAT("the same words, one row further in a tree"), false);
        if (glm_pass(e, doc[0] + p, depth, anc, GLM_LINE, p, NULL, 0) || glm_pass(e, doc[0] + p + 8, depth, anc, GLM_ROWS, p + 8, acc, 8)) exit(1);
        rows_of(e, b, GLM_ROWS); differ(a + 8*(size_t)GLM_VOCAB, b, GLM_ROWS - 8, WHAT("the same words, the pass cut 8 tokens later"), false);
        glm_lattice x[GLM_BLOCK], y[GLM_BLOCK];                           // the rows of a pass into the draft, with and without a draft after them
        reads(e, 0, 0, p); if (glm_pass(e, doc[0] + p, depth, anc, GLM_LINE, p, NULL, 0) || glm_draft(e, doc[0][p + 16], p + 16, acc, 16)) exit(1);
        memcpy(x, glm_lattices(e), sizeof x);
        reads(e, 0, 0, p); if (glm_pass(e, doc[0] + p, depth, anc, GLM_LINE, p, NULL, 0) || glm_feed(e, p + 16, acc, 16) || glm_draft(e, doc[0][p + 16], p + 16, NULL, 0)) exit(1);
        memcpy(y, glm_lattices(e), sizeof y);
        CHECK(!memcmp(x + 1, y + 1, sizeof x - sizeof *x), "%s", WHAT("16 rows given to the draft alone, then its guesses: the same"));
    }
    free(a); free(b); glm_close(e);
}
static void fit(int c, char **v) {
    const size_t MIB = 1 << 20; char err[256] = ""; size_t is = 0; const char *const i = c > 3 ? v[3] : NULL;
    glm_setup(0, 1); glm_engine *e = glm_open(v[1], v[2], CTX, err, sizeof err); glm_setup(0, 0); if (!e) { CHECK(false, "%s", err); return; }
    size_t was = left(); CHECK(glm_fit(e, NULL, 256*MIB, &is, err, sizeof err) == CTX && left() == was && is == was, "room enough: nothing changes, %zu MiB left", is/MIB);
    void *b = ballast(200*MIB);                                 // the others take all but 200 MiB
    int got = glm_fit(e, NULL, 256*MIB, &is, err, sizeof err);
    CHECK(got == CTX/2 && is >= 256*MIB && left() == is, "200 MiB left for 256: %d tokens, %zu MiB left", got, is/MIB);
    CHECK(glm_pass(e, doc[0], (int[1]){0}, (uint32_t[1]){1}, 1, CTX/2, NULL, 0) < 0, "no pass past the new context");
    if (got > 0) { reads(e, 0, 0, got - 64); CHECK(!works(e, 0, false) && !works(e, got - 12144, false) && left() == is, "it reads and writes up to the end, without more memory"); }
    if (i) {                                                    // the encoder is counted before it is there
        was = left(); got = glm_fit(e, i, 1, &is, err, sizeof err); const size_t told = is, had = left(); const int r = got > 0 ? glm_open_vision(e, i, err, sizeof err) : -1;
        CHECK(!r && left() >= told && had - left() > 20*MIB, "images: %d tokens, %zu MiB told once they are open, %zu then%s%s", got, told/MIB, left()/MIB, r ? ": " : "", r ? err : "");
    }
    cudaFree(b); b = ballast(20*MIB); got = glm_fit(e, NULL, (size_t)8192*MIB, &is, err, sizeof err);
    CHECK(got == -1 && strstr(err, "MiB left of"), "nothing helps: %s", got < 0 ? err : "accepted"); cudaFree(b); glm_close(e);
}
int main(int c, char **v) {
    if (c < 3) return 2;
    char err[256]; setvbuf(stdout, NULL, _IONBF, 0);
    for (int d = 0; d < 2; d++) for (int i = 0; i < CTX; i++) doc[d][i] = 1000 + rand() % 90000;
    if (want("memory")) memory(c, v);
    if (want("room")) room(c, v);
    if (want("lines")) lines(v);
    if (want("fit")) fit(c, v);
    if (want("setup")) setup(v);
    if (!want("rings") && !want("print")) return bad != 0;
    glm_engine *e = glm_open(v[1], v[2], CTX, err, sizeof err);
    if (!e) { printf("%s\n", err); return 1; }
    if (want("rings")) rings(e);
    if (want("print")) print(e);
    glm_close(e); printf(bad ? "glimmer card: %d failures\n" : "glimmer card: ok\n", bad); return bad != 0;
}
