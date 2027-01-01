// The GPU side of Glimmer without a GPU: a scripted reply, caches in host memory whose contents follow from the tokens
// before each position.  For the tests of the server, of the store and of the text side.
#include "../ds4_glimmer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#define GB 64
#define RB 96
struct glm_engine { int ctx, at, eyes; uint8_t *g, *r; glm_cand c; };
struct glm_io { glm_engine *e; uint8_t *b; };
volatile int fake_hold;                                         // while set, the engine is busy with whoever has it
int fake_ties;                                                  // more equal logits than the list of candidates holds: all are read
static const int REPLY[] = {' ', 't', 'o', '=', 'u', 's', 'e', 'r', 200023, 'o', 'k', 200008};
#define NREPLY ((int)(sizeof REPLY/sizeof *REPLY))
static const char *spoken;                                      // GLIMMER_FAKE_REPLY: the bytes of the reply, its recipient included, for " to=user|ok"
static int said(int at) {
    if (!spoken) return REPLY[at < NREPLY ? at : NREPLY - 1];
    const int n = (int)strlen(spoken); return at >= n ? 200008 : spoken[at] == '|' ? 200023 : (uint8_t)spoken[at];
}

glm_engine *glm_open(const char *target, const char *draft, int ctx, char *err, size_t nerr) {
    (void)target; (void)draft; (void)err; (void)nerr;
    spoken = getenv("GLIMMER_FAKE_REPLY");
    glm_engine *e = calloc(1, sizeof *e); e->ctx = ctx; e->g = calloc((size_t)ctx, GB); e->r = calloc(GLM_RING, RB); return e;
}
// GLIMMER_FAKE_FREE: MiB free on the card, unlimited without it.  A context takes 1000 MiB and 1 for 512 tokens, images 500.
int glm_room(const char *target, const char *draft, const char *vision, int ctx, int most, size_t margin, size_t *needed, size_t *left, char *err, size_t nerr) {
    (void)target; (void)draft;
    const char *f = getenv("GLIMMER_FAKE_FREE"); *left = f ? (size_t)atol(f) << 20 : (size_t)1 << 50;
    const int from = ctx ? ctx : most ? most : GLM_ROOM_MAX, to = ctx ? ctx : from < GLM_ROOM_MIN ? from : GLM_ROOM_MIN;
    for (int c = from; c >= to; c /= 2) {
        *needed = (size_t)(1000 + (vision ? 500 : 0) + c/512) << 20; if (*needed + margin <= *left) return c;
        snprintf(err, nerr, "not enough GPU memory for %d tokens: %zu MiB needed, %zu free", c, *needed >> 20, *left >> 20);
    }
    return -1;
}
int glm_setup(int line, int fit) { (void)line; (void)fit; return 0; }
// GLIMMER_FAKE_TAKEN: MiB that other programs took while the model loaded.
int glm_fit(glm_engine *e, const char *vision, size_t margin, size_t *left, char *err, size_t nerr) {
    const char *f = getenv("GLIMMER_FAKE_FREE"), *t = getenv("GLIMMER_FAKE_TAKEN"); const long is = (f ? atol(f) : 1L << 30) - (t ? atol(t) : 0);
    for (;; e->ctx /= 2) {
        const long m = is - 1000 - (vision || e->eyes ? 500 : 0) - e->ctx/512; *left = m > 0 ? (size_t)m << 20 : 0;
        if (*left >= margin) return e->ctx;
        if (e->ctx/2 < GLM_ROOM_MIN) break;
    }
    snprintf(err, nerr, "not enough GPU memory: once loaded with %d tokens, %zu MiB left", e->ctx, *left >> 20); return -1;
}
void glm_close(glm_engine *e) { if (e) { free(e->g); free(e->r); free(e); } }
static void say(glm_engine *e) {
    e->c.n = fake_ties ? 0 : 64;
    for (int i = 0; i < 64; i++) { e->c.v[i] = i ? 0.0f : 200.0f; e->c.id[i] = i ? 1000 + i : said(e->at); }
}
int glm_prefill(glm_engine *e, const int *tok, int n, int pos) {
    if (n < 1 || pos < 0 || pos + n > e->ctx) return -1;
    while (__atomic_load_n(&fake_hold, __ATOMIC_RELAXED)) usleep(2000);
    for (int i = 0; i < n; i++) { memset(e->g + (size_t)(pos + i)*GB, tok[i] & 255, GB); memset(e->r + (size_t)((pos + i) % GLM_RING)*RB, tok[i] & 255, RB); }
    e->at = 0; say(e); return 0;
}
int glm_pass(glm_engine *e, const int *tok, const int *depth, const uint32_t *anc, int n, int pos0, const int *acc, int n_acc) {
    (void)tok; (void)depth; (void)anc; (void)acc; (void)n_acc;
    if (n < 1 || pos0 + GLM_ROWS > e->ctx) return -1;
    e->at++; say(e); return 0;
}
const glm_cand *glm_cands(const glm_engine *e) { return &e->c; }
int glm_has_draft(const glm_engine *e) { (void)e; return 0; }
int glm_feed(glm_engine *e, int pos, const int *acc, int n_acc) { (void)e; (void)pos; (void)acc; (void)n_acc; return -1; }
int glm_draft(glm_engine *e, int anchor, int pos, const int *acc, int n_acc) { (void)e; (void)anchor; (void)pos; (void)acc; (void)n_acc; return -1; }
const glm_lattice *glm_lattices(const glm_engine *e) { (void)e; return NULL; }
int glm_logits(glm_engine *e, int row, float *out) { (void)row; for (int i = 0; i < GLM_VOCAB; i++) out[i] = (float)(i % 97)*0.01f; out[e->c.id[0]] = 200.0f; return 0; }
size_t glm_vram(const glm_engine *e) { (void)e; return 0; }
glm_io *glm_io_open(glm_engine *e) { glm_io *i = malloc(sizeof *i); i->e = e; i->b = malloc(glm_io_size(e)); return i; }
void glm_io_close(glm_io *i) { if (i) { free(i->b); free(i); } }
uint8_t *glm_io_buf(glm_io *i) { return i->b; }
size_t glm_io_size(const glm_engine *e) { (void)e; return (size_t)GLM_SEG*GB > (size_t)GLM_RING_PART*RB ? (size_t)GLM_SEG*GB : (size_t)GLM_RING_PART*RB; }
size_t glm_state_bytes(const glm_engine *e, int rings) { (void)e; return rings ? RB : GB; }
static int copy(glm_io *i, int rings, int from, int to, int put) {
    const size_t c = rings ? RB : GB;
    for (int p = from; p < to; p++) {
        uint8_t *a = (rings ? i->e->r + (size_t)(p % GLM_RING)*c : i->e->g + (size_t)p*c), *b = i->b + (size_t)(p - from)*c;
        if (put) memcpy(a, b, c); else memcpy(b, a, c);
    }
    return 0;
}
int glm_state_get(glm_io *i, int rings, int from, int to) { return copy(i, rings, from, to, 0); }
int glm_state_put(glm_io *i, int rings, int from, int to) { return copy(i, rings, from, to, 1); }
int glm_fingerprint(glm_engine *e, uint64_t out[4]) { (void)e; for (int i = 0; i < 4; i++) out[i] = (uint64_t)i + 1; return 0; }
int glm_open_vision(glm_engine *e, const char *mmproj, char *err, size_t nerr) { e->eyes = 1; (void)mmproj; (void)err; (void)nerr; return 0; }
int glm_encode(glm_engine *e, const uint8_t *rgb, int cols, int rows) { (void)e; (void)rgb; (void)cols; (void)rows; return 0; }
int glm_image_rows(glm_engine *e, float *out) { (void)e; (void)out; return -1; }
int glm_prefill_image(glm_engine *e, int pos) { (void)pos; e->at = 0; say(e); return 0; }
