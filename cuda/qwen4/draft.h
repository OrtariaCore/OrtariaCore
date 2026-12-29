/* The DFlash2 draft of Qwen4 (RadixArk, Apache 2.0): 7 proposals at once from the hidden states of the model.
 * Functions return 1 when they worked, else 0 after a message. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
enum { QD_WIDTH = 2048, QD_BLOCK = 8, QD_VOCAB = 248320, QD_MASK = 248077, QD_TAPS = 5 };
typedef struct qd_context qd_context;                    /* what the draft remembers of a conversation */

int  qd_open(const char *safetensors, const float *mask_row, int max_tokens);   /* mask_row: embedding of QD_MASK */
void qd_close(void);
size_t qd_bytes(void);                                    /* on the card, without the contexts */
qd_context *qd_context_new(void);
void qd_context_free(qd_context *c);
void qd_set_stream(void *stream);
int  qd_tap_of(int layer);                                /* which tap reads the attention input of this layer, -1: none */
uint32_t qd_vocab(void);                                  /* tokens a proposal can be, the first ones: DS4_QWEN4_DRAFT_VOCAB, 65536 */
/* The states of T tokens from pos on, tap after tap.  More than 8 tokens: the last tap ends the update.  Up to 8: the taps
 * are only copies to a fixed place, for a captured graph; qd_taken, after the five, says which positions they were. */
int  qd_tap(qd_context *c, int tap, const float *x, uint32_t pos, uint32_t T);
/* The same for n tokens from pos + at on, of a pass of T > 8: tap after tap, and in a tap from the first token to the last. */
int  qd_tap_part(qd_context *c, int tap, const float *x, uint32_t pos, uint32_t T, uint32_t at, uint32_t n);
int  qd_taken(qd_context *c, uint32_t pos, uint32_t T);
void qd_rewind(qd_context *c, uint32_t end);              /* tokens from `end` on were refused */
uint32_t qd_end(const qd_context *c);
/* The tokens a presence penalty applies to: a bit each, QD_VOCAB of them.  Copied to the card now. */
int  qd_seen(const uint32_t *mask);
/* The output head: 7 rows of 2048 states -> 7 rows of qd_vocab() logits, launched on `stream`. */
typedef int (*qd_head)(void *arg, const float *x, float *logits, void *stream);
/* The 7 tokens proposed after the one at position end(c), and the confidence in each.  Waits for them.  `key` tells the
 * heads apart: with the same context, logits and key the launches are those of the time before, and replayed as a graph.
 * penalty: of the tokens of the mask, so that the proposals resemble what will be drawn. */
int  qd_propose(qd_context *c, const float *anchor_row, int anchor, float penalty, float *logits, qd_head head, void *arg, uint64_t key, int *token, float *prob);
int  qd_replayed(const qd_context *c);                    /* tests: did the last one come from a graph? */
const float *qd_states(void);                             /* tests: the 7 rows given to the head */
/* The k <= 32 best of each row, best first, ties to the lower index; waits for them.
 * penalty != 0: taken off the tokens of the mask, and off seen[0 .. r] in row r. */
int  qd_top(const float *logits, uint32_t rows, int k, const int *seen, float penalty, int *token, float *value);
/* The same in two times: launched, then read once the stream was waited for. */
int  qd_top_start(const float *logits, uint32_t rows, int k, const int *seen, float penalty);
void qd_top_take(uint32_t rows, int k, int *token, float *value);
int  qd_ready(void);                                      /* loads the kernels of this file, or the first prompt does */
int  qd_top_open(void);                                   /* qd_top, qd_row and qd_seen without a draft */
int  qd_row(const float *logits, float *to, size_t n);    /* n <= QD_VOCAB values to the host */
#ifdef __cplusplus
}
#endif
