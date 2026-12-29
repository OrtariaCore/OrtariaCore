// Routed experts computed by the processor from the packed records in RAM, with the bits of expert_up and expert_down
// (iq.cuh) when their clamp is negative: same integers, same order of the float operations.  Needs AVX2, FMA and BMI2.
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { const uint8_t *up, *dn; int cnt; const int *pairs; } m5cpu_job;       // pair = token*K + rank
int m5cpu_known(int type);
int m5cpu_start(int threads);                      // helpers, once; they sleep when nothing comes for a while
// Starts n experts of one size, returns at once.  q[T][768], s[T][24][2]: latent as int8.  out[pair][768].  *done = value at the end.
// The arguments and what they point to must live until then.
void m5cpu_go(const m5cpu_job *j, int n, int up_type, int dn_type, const int8_t *q, const float *s, int K, float clamp, float *out, volatile int *done, int value);
void m5cpu_wait(void);                             // helps, then returns when nothing is left
#ifdef __cplusplus
}
#endif
