/* Recurrent state of a Qwen4 session after the first rows of a verified block; ds4_gpu_tensor must be declared before. */
#pragma once
#include <stdint.h>
typedef struct {
    uint32_t n, Hk, Hv, D, H, ple_width;             /* recurrent layers; H: rows of the n-gram history */
    ds4_gpu_tensor *from[48], *state[48], *hist_from[48], *hist[48], *qkv[48], *raw[48], *a[48], *b[48];
    ds4_gpu_tensor *ple_from, *ple_to, *ple_raw;
} ds4_gpu_qwen4_rewind_args;
