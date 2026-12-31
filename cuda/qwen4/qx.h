/* Qwen4 from packed low-bit weights: loading, experts on the card or in host memory, their products, the n-gram rows.
 * Every function returns 1 when it worked, else 0 after a message.  Records: cuda/mistral5/pack.h. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum { QX_LAYERS = 41, QX_EXPERTS = 256, QX_USED = 8, QX_SLOTS = 9, QX_WIDTH = 2048, QX_FF = 512, QX_ROWS = 8 };

/* off: place in the address range of the model; file, pos: where its bytes are on disk */
typedef struct { const char *name; uint64_t off, pos, bytes; int fd, type; uint32_t cols, rows; } qx_tensor;
typedef struct { qx_tensor gate, up, down, sh_gate, sh_up, sh_down; int used; } qx_layer;
typedef struct {
    const void *map;                     /* base of the offsets */
    const qx_tensor *dense; int n_dense; /* everything on the card but the experts */
    const qx_layer *layer; int n_layers;
    uint64_t reserve;                    /* bytes of the card to leave for the graph and the draft */
    uint64_t lend, kept;                 /* of `reserve`, what only chunks of prompts use, and what a decoded pass keeps of it: with a
                                          * copy of every expert in memory, or room for those that make way, experts live there between two prompts */
    uint64_t host_limit;                 /* bytes of host memory the experts may take, 0: no limit */
    uint64_t host_spare;                 /* of them, what second copies leave free */
    const char *profile;                 /* scores of a former run, may be NULL */
    /* One more layer, the predictor, or NULL: loaded before the others get what is left of the card, and always whole there.  Its
     * experts, the shared one too, have one type; its mixers in Q4_K are kept in Q8_0.  more_reserve: of `reserve`, what is only
     * for it.  It is given up when it fails to load, or when all the other experts fit the card without it and not with it. */
    const qx_layer *more; const qx_tensor *more_dense; int n_more;
    uint64_t more_reserve;
    uint64_t more_lend;                  /* 0, or the bytes chunks of prompts need: its experts take that much at least and lend it (qx_lend), a
                                          * copy of them stays in memory */
} qx_open_args;

int  qx_open(const qx_open_args *a);
void qx_close(void);
int  qx_active(void);
int  qx_reserve(int max_tokens);                        /* scratch for prompts of that many tokens a chunk */
uint64_t qx_reserve_bytes(int max_tokens);               /* and what it takes on the card */
/* A prompt layer by layer, for experts that are not all on the card: an absent one comes once for up to S tokens.  Their
 * activations wait in `near` (qx_major_near(room) bytes, the caller's), put there by qx_major_take, `at`: the first token.
 * qx_major: sum[T][2048] = the experts and the shared one, weighted, in units of 2^-32.  last: waits for the end. */
uint64_t qx_card_free(void);                             /* bytes of the card nobody has now */
int  qx_reserve_shared(int max_tokens);                  /* without the int8 activations of the experts: before each chunk the caller lends */
void qx_share(void *p, uint64_t bytes);                  /* a place for them, theirs until the experts of that chunk are computed */
uint64_t qx_pairs_bytes(int max_tokens);                 /* what that saves */
int  qx_major_reserve(int S);                            /* after qx_reserve, whose scratch it uses */
size_t qx_major_near(int S);
int  qx_major_take(void *near, int room, const float *x, int at, int T);
int  qx_major(int layer, long long *sum, const void *near, int room, const int *selected, const float *weights, const float *shared_gate, int T, int last);
/* Where the bytes at `off` are on the card, NULL when unknown.  packed: 1000 + type of the records, else 0. */
const void *qx_find(const void *map, uint64_t off, uint64_t bytes, int *packed);
typedef struct { uint64_t off; uint32_t rows; float *out; } qx_part;
void qx_set_stream(void *stream);                        /* where everything below runs */
int  qx_dense(int n, const qx_part *p, const float *x, const void *map, uint32_t T, uint32_t cols);   /* up to 8 matrices of one input; -1: not all of them are packed */
int  qx_mix(float *out, const float *xn, const float *lo, const void *map, uint64_t up, uint32_t T);    /* -1: not packed */
/* The experts of a layer: part[T][9][2048] from x[T][2048] and the choices of the router (T x 8), the shared one last. */
int  qx_moe(int layer, float *part, const float *x, const int *selected, uint32_t T);
/* The same for T <= 8 in two halves when they are not all on the card: launches that never change, then the host's part. */
int  qx_full(void);
void qx_fuse(int on);                                    /* around the launches of a decoded pass: kernels leave int8 for the next product */
int  qx_moe_front(const float *x, const int *selected, uint32_t T);
int  qx_moe_back(int layer, float *part, uint32_t T);
/* The predictor of qx_open_args: what it would take, 0 when its types are unknown; what it takes, 0 when it is not there. */
uint64_t qx_more_need(const qx_tensor *dense, int n_dense, const qx_layer *layer);
int      qx_ready(void);                                   /* loads the kernels of this file, or the first prompt does */
uint64_t qx_more_bytes(void);
int  qx_more_moe(float *part, const float *x, const int *selected);      /* a token */
int  qx_resync(void);                                    /* after a pass that failed between the two */
int  qx_after_prompt(void);                              /* bring the experts the prompt used to the card */
/* Bytes of the experts the card will hold, before qx_open: `total`, all of them; budget: what the card has for them and their stage;
 * the scratch of a prompt, of a decoded pass; qx_open_args.host_limit.  places: 0, or the bytes prompts will be lent. */
uint64_t qx_holds(const qx_layer *layer, int n_layers, uint64_t total, uint64_t budget, uint64_t lend, uint64_t kept, uint64_t host_limit, uint64_t *places);
void *qx_lent(uint64_t *bytes);                          /* the region to lend, NULL: `reserve` is free as asked */
int  qx_lend(void);                                      /* before a chunk of a prompt: the experts that live there leave */
int  qx_lend_back(void);                                 /* before a decoded pass: the most used of the absent ones come */
int  qx_save_profile(const char *path);

/* uses, hits: experts of a layer, once a pass; asked, found: the same for each token; waited: seconds for the choices of the router */
typedef struct { uint64_t uses, hits, asked, found, bytes_in, bytes_out, swaps; double resident; int full, copies; uint64_t vram_experts, vram_dense, host; double waited; } qx_stats;
void qx_get_stats(qx_stats *s, int reset);

/* n-gram rows in IQ4_NL: 16 rows of 128 values for a token */
int  qx_ngram_open(int fd, uint64_t pos, uint64_t rows, int in_memory);      /* in_memory: when the RAM holds them, else from the disk */
int  qx_ngram_in_memory(void);
int  qx_ngram_begin(const uint32_t *rows, size_t n);      /* starts the reads of at most 256 rows */
int  qx_ngram_more(const uint32_t *rows, size_t n);       /* more rows for the same batch, 256 in all; 0: the batch is given up */
int  qx_ngram_end(float *out);                            /* waits for them: n x 128 values */
int  qx_ngram_read(const uint32_t *rows, size_t n, float *out);
/* rows asked, found in the cache (DS4_QWEN4_PLE_CACHE_MIB), asked twice in a batch, read; seconds spent in qx_ngram_end */
typedef struct { uint64_t asked, hits, twice, reads; double waited; } qx_ngram_stats;
void qx_ngram_get_stats(qx_ngram_stats *s, int reset);
void qx_ngram_close(void);
#ifdef __cplusplus
}
#endif
