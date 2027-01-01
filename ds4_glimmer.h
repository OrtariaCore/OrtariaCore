// Muse Glimmer 1.5 30B on one CUDA card (24, 16 or 12 GB, text and images, one request at a time).
#ifndef DS4_GLIMMER_H
#define DS4_GLIMMER_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// ---- GGUF ----------------------------------------------------------------------------------
enum { GLF_F32 = 0, GLF_F16 = 1, GLF_Q4_1 = 3, GLF_Q8_0 = 8, GLF_Q2_K = 10, GLF_Q4_K = 12, GLF_Q5_K = 13, GLF_IQ2_XXS = 16, GLF_IQ2_XS = 17,
       GLF_IQ3_XXS = 18, GLF_IQ1_S = 19, GLF_IQ3_S = 21, GLF_IQ2_S = 22, GLF_IQ4_XS = 23, GLF_BF16 = 30 };
typedef struct { char *name; int type, ndim; int64_t dims[4]; const uint8_t *data; size_t size; } glf_tensor;
typedef struct { char *key; int type, atype; uint64_t n; const uint8_t *data; } glf_kv;   // type 9: array of atype
typedef struct {
    int fd; uint8_t *map; size_t size;
    int nt, nkv; glf_tensor *t; glf_kv *kv;
} glf_file;
glf_file *glf_open(const char *path, char *err, size_t nerr);
void glf_close(glf_file *f);
const glf_tensor *glf_find(const glf_file *f, const char *name);
const glf_kv *glf_key(const glf_file *f, const char *key);
// Copies n bytes of the file, data pointing into its map, on GLF_THREADS threads: on a network share the page faults
// of one thread take three times as long.  0, or -1.
#define GLF_THREADS 8
int glf_read(const glf_file *f, const uint8_t *data, void *dst, size_t n);

// ---- GPU engine ------------------------------------------------------------------------------
#ifndef GLM_ROWS
#define GLM_ROWS   24          // rows of a pass, GL_TREE of the GPU side
#endif
#define GLM_LINE   32          // rows of a pass over one line of tokens copied from the text, where glm_setup allows it
#define GLM_BLOCK  16          // positions of a draft block
#define GLM_VOCAB  202048
#define GLM_CAND   252
#define GLM_FAR    8192        // committed positions from which a pass of 8 or 16 rows costs less than one of GLM_ROWS
typedef struct { int n, pad[7]; float v[GLM_CAND]; int id[GLM_CAND]; } glm_cand;  // n < 0: use glm_logits

typedef struct { int id[16]; float s[16][16]; } glm_lattice;      // s[predecessor][candidate]

typedef struct glm_engine glm_engine;
glm_engine *glm_open(const char *target, const char *draft, int ctx, char *err, size_t nerr);
// Before minutes of reading: whether the memory that is free now holds the model, ctx tokens of context, and the draft and the
// image encoder if they are given.  ctx 0: the largest of most (0: GLM_ROOM_MAX), half of it, .. GLM_ROOM_MIN that also leaves margin bytes.
// Returns the context, or -1 with the figures in err.  needed, left: bytes for the last context looked at, and free.
#define GLM_ROOM_MAX 1048576
#define GLM_ROOM_MIN 32768
int  glm_room(const char *target, const char *draft, const char *vision, int ctx, int most, size_t margin, size_t *needed, size_t *left, char *err, size_t nerr);
void glm_close(glm_engine *e);
// Before glm_room and glm_open.  line: passes of GLM_LINE rows, for glm_gen.copy; what they take is counted.  fit: glm_open does not
// look at what is left, the caller does with glm_fit.  Returns whether the card side has such passes: none on a Radeon.
int  glm_setup(int line, int fit);
// What is free once the engine is open, in *left.  Less than margin bytes: shorter caches take the place of these, GLM_ROOM_MIN tokens
// at least.  vision: an encoder still to be opened, whose memory is set aside.  Returns the context, or -1 with the figures in err.
// Nothing of a conversation is kept.
int  glm_fit(glm_engine *e, const char *vision, size_t margin, size_t *left, char *err, size_t nerr);
// Appends n tokens at position pos.  all_logits: the logits of every row stay readable (n <= GLM_ROWS).
int  glm_prefill(glm_engine *e, const int *tok, int n, int pos);
// One pass over a tree of n <= GLM_ROWS rows on top of pos0 committed positions.  The accepted rows of the
// previous pass (acc, n_acc) are committed first, at pos0 - n_acc.  n > GLM_ROWS: a line of GLM_LINE rows, after glm_setup.
int  glm_pass(glm_engine *e, const int *tok, const int *depth, const uint32_t *anc, int n, int pos0, const int *acc, int n_acc);
const glm_cand *glm_cands(const glm_engine *e);
// Injects the accepted rows of the last pass into the draft, then drafts 15 positions after the anchor at pos.
int  glm_has_draft(const glm_engine *e);                      // without one, a pass writes one token
int  glm_draft(glm_engine *e, int anchor, int pos, const int *acc, int n_acc);
int  glm_feed(glm_engine *e, int pos, const int *acc, int n_acc);       // injects them without drafting: up to GLM_LINE
const glm_lattice *glm_lattices(const glm_engine *e);           // [16], entry 0 unused
int  glm_logits(glm_engine *e, int row, float *out);            // raw logits of a row of the last pass
size_t glm_vram(const glm_engine *e);

// ---- state of a conversation -------------------------------------------------------------------------
// The caches of positions [0, P): all of them for the global layers, the last GLM_WINDOW at least for the local
// layers and the draft, whose rings hold GLM_RING positions.  Nothing else outlives a pass.
#define GLM_SEG       8192      // most positions of the global layers copied at once
#define GLM_RING      4096
#define GLM_WINDOW    2048
#define GLM_RING_PART 512       // most positions of the rings copied at once
typedef struct glm_io glm_io;                                   // a stream and a pinned buffer, for one thread
glm_io *glm_io_open(glm_engine *e);
void glm_io_close(glm_io *io);
uint8_t *glm_io_buf(glm_io *io);
size_t glm_io_size(const glm_engine *e);
size_t glm_state_bytes(const glm_engine *e, int rings);         // of one position
int  glm_state_get(glm_io *io, int rings, int from, int to);    // caches -> buffer, while the engine writes elsewhere
int  glm_state_put(glm_io *io, int rings, int from, int to);
int  glm_fingerprint(glm_engine *e, uint64_t out[4]);           // weights on the card: model and draft, image encoder

// ---- images (optional) -----------------------------------------------------------------------------
#define GLM_IMAGE_TOKENS 1024   // most tokens of an image
#define GLM_IMAGE_PATCH  28     // pixels of the side of a token
int  glm_open_vision(glm_engine *e, const char *mmproj, char *err, size_t nerr);
// Size of an image in tokens, and the pixels the encoder takes: cols*28 x rows*28 RGB.  -1: out of memory.
void glm_image_grid(int width, int height, int *cols, int *rows);
#define GLM_IMAGE_BYTES(tokens) ((size_t)(tokens)*GLM_IMAGE_PATCH*GLM_IMAGE_PATCH*3)
int  glm_image_resize(uint8_t *out, const uint8_t *rgb, int width, int height, int cols, int rows);
// Encodes an image, its cols*rows vectors stay on the card until the next one.
int  glm_encode(glm_engine *e, const uint8_t *rgb, int cols, int rows);
int  glm_image_rows(glm_engine *e, float *out);                 // the vectors, for checks
int  glm_prefill_image(glm_engine *e, int pos);                 // appends the encoded image at position pos

// ---- generation: DFlash2 tree drafts, exact sampling from the target -----------------------------
uint64_t glm_philox(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1);
double glm_gumbel(uint32_t seed, uint64_t step, int id);
double glm_noise(uint64_t bits);                                       // Gumbel noise of 64 random bits, always finite
struct glg;                                                     // constraint on the output, ds4_glimmer_guide.h
typedef struct { float temp, top_p; int top_k; uint32_t seed; } glm_sampling;   // temp <= 0: greedy; top_k <= 64

typedef struct { int n; int tok[GLM_ROWS], depth[GLM_ROWS], parent[GLM_ROWS]; uint32_t anc[GLM_ROWS]; float logp[GLM_ROWS]; } glm_tree;
// Best-first tree of at most max nodes after the root (row 0 = anchor), rows sorted by depth.
// step: number of the next draw, whose noise is known.  pace: null for all the nodes, or what cuts the tree to 7, 15, ..
// of them when more would not pay.  guide: null, or the constraint and its state after the anchor.
typedef struct { float cost[GLM_ROWS/8]; double yield, spent; } glm_pace;   // ms of a draft and a pass with 8, 16, .. rows; tokens expected and ms of the recent passes
void glm_tree_build(glm_tree *t, int anchor, const glm_lattice *l, const glm_sampling *s, uint64_t step, int max, glm_pace *pace, struct glg *guide, int state);
// Samples a token from the candidates of a row, in raw logits.
int  glm_sample(const glm_cand *c, const glm_sampling *s, uint64_t step);   // step: index of the draw in the sequence

// What the text already holds is proposed again when its last words come back: text is where the caller keeps the tokens of
// the prompt and of the reply, all those before the anchor at each step.  It takes the place of the least likely nodes of a
// tree, never more rows, so a pass costs the same.  Off unless DS4_GLIMMER_LOOKUP=1: +11 % on the correction of a text, and another
// place in the tree rounds a row otherwise, so the text at temperature 0 can be another one.
struct glm_seen *glm_seen_new(const int *text);
void glm_seen_free(struct glm_seen *s);
// A whole passage that comes back: its next GLM_LINE - 1 tokens make a line, without the draft, in the passes of glm_setup(1, ..).
// text: as above; ctx: of the engine.  Not for a reply with a guide.  Off unless DS4_GLIMMER_COPY=1, see docs/SPECULATIVE_DECODING.md.
struct glm_copy *glm_copy_new(const int *text, int ctx);
void glm_copy_free(struct glm_copy *c);
void glm_tree_follow(glm_tree *t, const int *path, int n, float first, float next);     // first, next: the chance of path[0], then of each token after a right one

typedef struct {
    glm_engine *e;
    glm_sampling smp;
    uint64_t step;                      // draws made
    int anchor, pos;                    // next token to feed, committed positions (acc included)
    int acc[GLM_LINE], n_acc;            // rows of the last pass that the engine still has to commit
    glm_pace pace;
    struct glm_seen *seen;              // set after the start: proposals from the text itself, or null
    struct glm_copy *copy; int need;    // set after the start: whole passages from the text, or null; length of the match asked for
    struct glg *guide; int state;       // constraint and its state after the anchor, or null
    long passes, accepted, reads, lines, copied;   // lines: passes over a copied passage, copied: the tokens they gave; reads: rows whose logits a constraint had to read
    double ms_draft, ms_tree, ms_pass, ms_walk;
} glm_gen;
int glm_gen_start(glm_gen *g, glm_engine *e, const int *tok, int n, int keep, const glm_sampling *s);  // first token; -1: the card failed, -2: only this reply did; keep: positions already in the cache
// With a guide the forbidden tokens leave before top_k and top_p, and the law of the others is the model's.
int glm_gen_start_guided(glm_gen *g, glm_engine *e, const int *tok, int n, int keep, const glm_sampling *s, struct glg *guide);
int glm_gen_step(glm_gen *g, int out[GLM_LINE], int (*is_end)(int));                                     // tokens of one pass, or -1 or -2

#ifdef __cplusplus
}
#endif
#endif
