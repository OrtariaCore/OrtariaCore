#pragma once
#include <stdint.h>

/* A decoded layer in few launches, packed weights only (cuda/mistral5/iq_layer.cuh).  Offsets are in the model file. */
typedef struct { const ds4_gpu_tensor *u, *u_add; uint64_t write_logit, retain_logit; float max_forget; } ds4_m5_write;      /* pending write to the wide residual; u NULL: none */
typedef struct { uint64_t logit, norm; ds4_gpu_tensor *out; int slot; uint64_t ln_g, ln_b; ds4_gpu_tensor *ln_out; int ln_slot; } ds4_m5_read;   /* ln_out: iq_turn; ln_slot: iq_join */
typedef struct { const ds4_gpu_tensor *x[3]; ds4_gpu_tensor *sum; int n; ds4_m5_read r[2]; } ds4_m5_sum;
typedef struct { uint64_t offset, bytes; uint32_t type, rows; ds4_gpu_tensor *out; const ds4_gpu_tensor *x; int slot; } ds4_m5_matrix;
typedef struct { uint64_t bias; const ds4_gpu_tensor *logits, *latent; ds4_gpu_tensor *top_idx, *top_w; int32_t *host; uint32_t K, latent_type; int bias_logit; float scale; int slot, partial; struct ds4_m5_cpu_side *cpu; const ds4_gpu_tensor *places; uint64_t places_off; } ds4_m5_route;   /* partial: the table may leave picks out (one token).  places: two words an expert from places_off on, all on the card: no table to wait for */
/* DS4_M5_CPU_EXPERTS: pinned, what the card and the processor hand each other.  The table of experts ends with four words more:
 * a bit for each pick the processor computes (two words), then the value `done` takes once these are in out[]. */
struct ds4_m5_cpu_side { int32_t done, pad[15]; int8_t q[4 * 768]; float s[4 * 24 * 2]; float out[60 * 768]; };
typedef struct { const uint8_t *up, *dn; int cnt; const int *pairs; } ds4_m5_cpu_job;   /* pair: token * K + rank */
int ds4_gpu_m5_cpu_start(int threads, uint32_t up_type, uint32_t dn_type);              /* 0: this processor or these weights will not do */
void ds4_gpu_m5_cpu_go(struct ds4_m5_cpu_side *c, const ds4_m5_cpu_job *j, int n, uint32_t up_type, uint32_t dn_type, uint32_t K, float clamp, int32_t value);
int ds4_gpu_m5_iq_turn(ds4_gpu_tensor *R, const void *map, uint64_t size, const ds4_m5_write *w, int n, const ds4_m5_read *r,
                       const ds4_gpu_tensor *latent, int latent_slot, uint32_t T, float eps);
int ds4_gpu_m5_iq_join(int nj, const ds4_m5_sum *j, const void *map, uint64_t size, uint32_t T, float eps);
int ds4_gpu_m5_iq_dense_in(int n, const ds4_m5_matrix *m, const void *map, uint64_t size, uint32_t cols, uint32_t T, int route, int act, float clamp);   /* route: the two are the router and the latent projection of ds4_gpu_m5_iq_routed */
int ds4_gpu_m5_route_wait(const int32_t *host);
int ds4_gpu_m5_iq_gdp_out(const ds4_gpu_tensor *o, const ds4_gpu_tensor *gate, const void *map, uint64_t size, uint64_t norm, int slot, uint32_t T, uint32_t dim, float eps);
/* To launch after its router, on any stream.  M5_PICK: picks, gives the picks to r->host.  M5_COMPUTE: waits for the table `order`, computes. */
enum { M5_PICK = 1, M5_COMPUTE = 2 };
int ds4_gpu_m5_iq_routed(int slot_out, ds4_gpu_tensor *moe_h, const ds4_m5_route *r,
                         const ds4_gpu_tensor *up_pool, const ds4_gpu_tensor *dn_pool, uint32_t up_type, uint32_t dn_type,
                         ds4_gpu_tensor *jobs, uint64_t jobs_off, uint32_t T, float clamp, const void *map, uint64_t size, uint64_t norm, float eps,
                         const int32_t *order, const ds4_gpu_tensor *ready, int what);
/* Experts that follow a table already sent (JOB_LATE): all the up parts, a mark, all the down parts, a mark.  marks: last value given, by this call too. */
int ds4_gpu_m5_expert_late(uint32_t n, ds4_gpu_tensor *const *up, ds4_gpu_tensor *const *dn, uint64_t up_bytes, uint64_t dn_bytes, const int32_t *slot,
                           void *const *ram_up, void *const *ram_dn, ds4_gpu_tensor *ready, int32_t *marks);
