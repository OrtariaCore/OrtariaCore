// Launches of the packed low-bit kernels (iq.cuh, iq_batch.cuh).  Every function returns 1 when it launched, else 0.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

struct m5iq_part { const void *w; float *out; int type, rows; const float *x; int slot; };   // type: GGUF type without M5R_BASE; x and slot: input, m5iq_dense_in only

int m5iq_reserve(int max_tokens, int max_cols, size_t *bytes);        // buffers of the quantized activations, once
void m5iq_wide(int columns);                                          // products of more columns take 128 a block, not 64: half the readings of a matrix, more registers, same bits.  0: never
int m5iq_wide_from(void);                                             // that number, INT_MAX for never
void m5iq_across(int on);                                             // prompts: the blocks that read the same weights run together, same bits.  Off at first
int m5iq_goes_across(void);
void m5iq_deep(int blocks);                                            // prompts: blocks of 64 rows, not 32, when a product has that many of them at least, same bits.  0, at first: never
int m5iq_deep_from(void);
int  m5iq_ready(void);                                                 // CUDA loads the kernels of a file with the first of them: here instead of in the first prompt (40 ms)
void m5iq_half(int on);                                                // m5iq_dense, more than 16 tokens: the BF16 matrices by iq_half.cuh, 3 to 6 times faster, other last bits.  Off at first
int m5iq_parts(int parts, const m5iq_part &p, const float *x, int T, int cols, cudaStream_t st);      // Q8_0, more than 16 tokens: out[parts][T][rows], the sums over each part of the columns
// A kernel launched next writes the T rows of x itself, in int8 and by 8 as quantize_tiled does: the m5iq_dense that follows, of this x, takes them.  0: do not
int m5iq_tiled(const float *x, int T, int cols, int8_t **q, float2 **s);
int m5iq_known(int type, int cols, int rows);                         // is there a kernel for this shape?
// up to 8 matrices of the same input
int m5iq_dense(int n, const m5iq_part *p, const float *x, int T, int cols, cudaStream_t st);
int m5iq_dense_rows(int n, const m5iq_part *p, const float *x, int T, int cols, cudaStream_t st);   // the same, T <= 16, always the bits of T = 1
// Kernels that turn their output into int8 themselves, for the product that comes next.  Between m5iq_fuse(1) and m5iq_fuse(0) only,
// at most 8 tokens: m5iq_make gives the place for the T rows of x and remembers x; m5iq_dense_rows then finds them there.
// Whoever writes x otherwise says m5iq_spoil(x).
enum { IQ_WIDE_ROWS, IQ_MIXED, IQ_BLOCK_OUT, IQ_MADE };
void m5iq_fuse(int on);
int m5iq_make(int place, const float *x, int T, int cols, int8_t **q, float2 **s);     // 0: not now
int m5iq_made(const float *x, int T, int cols);                                        // the place, -1: none
void m5iq_spoil(const float *x);
// Another kernel already turned the T rows of x into int8, as `quantize` would: m5iq_dense_rows takes q and s whenever it is given x, until m5iq_lend(0, ..).
void m5iq_lend(const float *x, int T, int cols, const int8_t *q, const float2 *s);
void m5iq_place(int place, int8_t **q, float2 **s);                                    // T <= 8 rows of at most 8192 values
int *m5iq_counts(void);                                                                // 8 counters at 0 for the blocks of a launch
// Decode, T <= 4: J as `jobs` in iq.cuh, h: T*K*(4096 + 1024) bytes, out[T*K][768]
int m5iq_experts(const void *J, int max_jobs, const void *up, const void *dn, int up_type, int dn_type, const float *latent, void *h, float *out, int T, int K, float clamp, cudaStream_t st, int slot = -1, const int *ready = 0);   // slot: latent already there; ready: see JOB_LATE
#ifdef __HIP_PLATFORM_AMD__
// The same, latent in `slot`, when the weights of some experts are still on their way: those run last, after the events of their copies.
int m5iq_experts_late(const void *J, int max_jobs, const void *up, const void *dn, int up_type, int dn_type, void *h, float *out, int T, int K, float clamp, cudaStream_t st, int slot, cudaEvent_t up_there, cudaEvent_t dn_there);
#endif
// Prompts: activations of a whole chunk quantized once, then batches of experts
int m5iq_batch_begin(const float *latent, int T, cudaStream_t st);
int m5iq_batch(const void *up, const void *dn, int up_type, int dn_type, const int *src, const int *dst, const int *bounds, const int *xmap,
               int rows, int experts, int max_cols, void *h, float *out, float clamp, cudaStream_t st);

// ---- A decoded layer in few launches (iq_layer.cuh), T <= 4, 3072 values, 3 streams.  Quantized activations live in 5 slots.
struct m5iq_route { const float *bias; float *w; int *idx, *host; int K, bias_logit; float scale; int slot; const float *logits, *latent; int8_t *host_q; float *host_s; const int *places; };    // places: two words for each of the 512 experts, all on the card: the table is made there, `order` is not read.  host: pinned; a flag set to 1 at the end, then the experts.  slot: receives the latent input as int8, before the flag; host_q and host_s (pinned, may be NULL) too
struct m5iq_read { const float *logit, *norm; float *out; int slot; const float *ln_g, *ln_b; float *ln_out; int ln_slot; };    // ln_out: m5iq_turn only; ln_slot > 0: m5iq_join only
struct m5iq_sum { const float *x[3]; float *sum; int n; m5iq_read r[2]; };
// matrices whose inputs are ready in slots (floats in x for BF16).  route: the two are the router, 512 rows of F32, and the latent projection.  act >= 0: squared ReLU of the only result, into that slot.
int m5iq_dense_in(int n, const m5iq_part *p, int T, int cols, int route, int act, float clamp, cudaStream_t st);
// After the router, best on another stream: picks if `pick`, then, unless order is NULL, waits for order[0] != 0 (pinned) and copies `words` ints from order + 4 to J.
int m5iq_order(const m5iq_route *r, int latent_type, int T, bool pick, const int *order, void *J, int words, const int *ready, cudaStream_t st);
int m5iq_turn(float *R, const float *u, const float *u_add, const float *write_logit, const float *retain_logit, float max_forget, int n, const m5iq_read *r,
              const float *latent, int latent_slot, int T, float eps, cudaStream_t st);
// x = x[0] + x[1] + x[2] -> sum, then RMS norms of x.  Two of them: their results are side by side in the slot.
int m5iq_join(int nj, const m5iq_sum *j, int T, float eps, cudaStream_t st);
int m5iq_gdp_out(const float *o, const float *gate, const float *w, int slot, int T, int dim, float eps, cudaStream_t st);
int m5iq_gather(const float *x, const int *idx, const float *w, const float *norm, int slot, int T, int K, float eps, const void *J, cudaStream_t st,
                const int *cpu = 0, const int *done = 0, const float *hx = 0);        // J: the table of m5iq_experts when it leaves some out.  cpu: see gather() in iq_layer.cuh
int m5iq_quant_slot(const float *x, int slot, int n, cudaStream_t st);        // tests: fills a slot from floats
